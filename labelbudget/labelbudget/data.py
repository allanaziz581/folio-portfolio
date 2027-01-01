"""The digits set from scikit-learn, split once per seed, with label budgets that contain each other."""
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def split(y, seed):
    """Row numbers for 60% train, 20% validation and 20% test, each with the same share of every digit."""
    train, rest = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    return train, val, test


def label_order(y, seed):
    """Positions in the order in which labels are bought: one of every class, then a second of every class, and so on."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(y))
    turn = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        mine = shuffled[y[shuffled] == c]
        turn[mine] = np.arange(len(mine))
    return shuffled[np.argsort(turn[shuffled], kind="stable")]


class Data:
    """Training and validation data for one seed. The test set can be opened once, after training."""

    def __init__(self, seed):
        raw = load_digits()
        x = torch.tensor(raw.images / 8 - 1, dtype=torch.float32).unsqueeze(1)  # pixels are 0 to 16; no statistics are fitted
        y = torch.tensor(raw.target)
        self.rows = train, val, test = split(raw.target, seed)
        self.x, self.y = x[train], y[train]
        self.x_val, self.y_val = x[val], y[val]
        self._order = torch.tensor(label_order(raw.target[train], seed))
        self._test = x[test], y[test]

    def budget(self, share):
        """Positions in the training set whose labels may be used, never fewer than one per class."""
        return self._order[: max(10, round(share * len(self.y)))]

    def open_test(self):
        if self._test is None: raise RuntimeError("the test set was already read")
        test, self._test = self._test, None
        return test
