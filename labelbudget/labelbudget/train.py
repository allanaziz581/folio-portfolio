"""Training loops. Nothing here can reach the test set: every function is given training and validation data only."""
import copy

import torch
from torch.nn import functional as F

from .models import Masked


@torch.no_grad()
def predict(model, x):
    return model.eval()(x)


def fit(model, x, y, x_val, y_val, lr, cfg, seed):
    """Train, check validation every few steps, and return the best model seen with its (accuracy, -loss) and step."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    best, state, at, step = (-1.0, 0.0), None, 0, 0
    while step < cfg["max_steps"] and step - at < cfg["patience"] * cfg["eval_every"]:
        for i in torch.randperm(len(x), generator=g).split(cfg["batch"]):
            model.train()
            opt.zero_grad()
            F.cross_entropy(model(x[i]), y[i]).backward()
            opt.step()
            step += 1
            if step % cfg["eval_every"] == 0:
                out = predict(model, x_val)
                score = (out.argmax(1) == y_val).float().mean().item(), -F.cross_entropy(out, y_val).item()
                if score > best: best, state, at = score, copy.deepcopy(model.state_dict()), step
            if step >= cfg["max_steps"]: break
    model.load_state_dict(state)
    return model, best, at


def fit_best_lr(build, lrs, *args):
    """The same procedure for every method: one run per learning rate, and validation picks."""
    runs = [(*fit(build(), *args[:4], lr, *args[4:]), lr) for lr in lrs]
    return max(runs, key=lambda r: r[1])


def pretrain(encoder, x, x_val, mask, vit, cfg, seed):
    """Masked reconstruction without labels. Keeps the epoch with the lowest error on validation images."""
    torch.manual_seed(seed)
    model = Masked(encoder, vit["dim"], vit["heads"], mask)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(seed)
    best, state, at = float("inf"), None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        for i in torch.randperm(len(x), generator=g).split(cfg["batch"]):
            opt.zero_grad()
            model(x[i], g).backward()
            opt.step()
        with torch.no_grad(): loss = model(x_val, torch.Generator().manual_seed(0)).item()  # same masks every time
        if loss < best: best, state, at = loss, copy.deepcopy(encoder.state_dict()), epoch
    encoder.load_state_dict(state)
    return encoder, best, at
