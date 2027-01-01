"""A small convolutional network, a small vision transformer, and the decoder used for pretraining."""
import torch
from torch import nn

SIDE, PATCH = 8, 2
GRID = SIDE // PATCH
TOKENS = GRID * GRID


def patches(x):
    """(batch, 1, 8, 8) to (batch, 16, 4): the 2x2 patches, row by row."""
    b = len(x)
    return x.reshape(b, GRID, PATCH, GRID, PATCH).transpose(2, 3).reshape(b, TOKENS, PATCH * PATCH)


def sincos(dim):
    """Fixed 2D positions: half of the channels encode the row, half the column."""
    freq = 1 / 100 ** (torch.arange(dim // 4) / (dim // 4))
    angle = torch.arange(GRID)[:, None] * freq
    line = torch.cat([angle.sin(), angle.cos()], 1)
    return torch.cat([line.repeat_interleave(GRID, 0), line.repeat(GRID, 1)], 1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def split_heads(self, x):
        b, n, d = x.shape
        return self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)

    def forward(self, x):
        q, k, v = self.split_heads(x)
        weight = (q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5).softmax(-1)
        return self.out((weight @ v).transpose(1, 2).reshape(x.shape))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim), nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, dim, depth, heads, position):
        super().__init__()
        self.embed = nn.Linear(PATCH * PATCH, dim)
        if position == "learned": self.position = nn.Parameter(torch.randn(TOKENS, dim) * 0.02)
        elif position == "sincos": self.register_buffer("position", sincos(dim))
        elif position == "none": self.register_buffer("position", torch.zeros(TOKENS, dim))
        else: raise ValueError(f"unknown position {position!r}")
        self.blocks = nn.Sequential(*(Block(dim, heads) for _ in range(depth)))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, keep=None):
        """One vector per patch. With `keep` (batch, k), the other patches are never seen."""
        t = self.embed(patches(x)) + self.position
        if keep is not None: t = t.gather(1, keep[..., None].expand(-1, -1, t.shape[-1]))
        return self.norm(self.blocks(t))


class ViT(nn.Module):
    def __init__(self, dim, depth, heads, position):
        super().__init__()
        self.encoder, self.head = Encoder(dim, depth, heads, position), nn.Linear(dim, 10)

    def forward(self, x):
        return self.head(self.encoder(x).mean(1))


class Masked(nn.Module):
    """Hide some patches, encode the rest, and predict the pixels of the hidden ones."""

    def __init__(self, encoder, dim, heads, mask):
        super().__init__()
        self.encoder, self.kept = encoder, TOKENS - round(mask * TOKENS)
        self.token = nn.Parameter(torch.zeros(dim))
        self.register_buffer("position", sincos(dim))  # the decoder always knows where a patch belongs
        self.decoder, self.pixels = Block(dim, heads), nn.Linear(dim, PATCH * PATCH)

    def forward(self, x, generator):
        """Mean squared error on the hidden patches only."""
        order = torch.rand(len(x), TOKENS, generator=generator).argsort(1)
        keep, hidden = order[:, : self.kept], order[:, self.kept :]
        seen = self.encoder(x, keep)
        full = self.token.expand(len(x), TOKENS, -1).scatter(1, keep[..., None].expand_as(seen), seen)
        guess = self.pixels(self.decoder(full + self.position))
        pick = hidden[..., None].expand(-1, -1, PATCH * PATCH)
        return (guess.gather(1, pick) - patches(x).gather(1, pick)).square().mean()


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def layer(i, o): return [nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU()]
        self.body = nn.Sequential(*layer(1, 32), *layer(32, 64), nn.MaxPool2d(2), *layer(64, 128))
        self.head = nn.Linear(128, 10)
        self.to(memory_format=torch.channels_last)  # about twice as fast on a CPU

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))
