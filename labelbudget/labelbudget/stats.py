"""Statistics for the report: paired bootstrap intervals and the smallest budget that reaches a target."""
import numpy as np


def paired_interval(a, b, draws=10_000, seed=0):
    """Mean of a - b and its 95% interval. a and b are (seeds, images) of 0/1 correctness on the same images.

    Each draw picks seeds with replacement, then images within each picked seed, so the interval
    covers both sources of chance: the split and initial weights, and which images were in the test set.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    seeds, images = d.shape
    means = np.empty(draws)
    for start in range(0, draws, 500):
        n = min(500, draws - start)
        s = rng.integers(seeds, size=(n, seeds, 1))
        means[start : start + n] = d[s, rng.integers(images, size=(n, seeds, images))].mean((1, 2))
    return d.mean(), *np.percentile(means, [2.5, 97.5])


def first_to_reach(target, accuracy):
    """Smallest number of labels whose mean accuracy is at least the target, or None. accuracy: labels -> per-seed values."""
    return min((n for n, v in accuracy.items() if np.mean(v) >= target - 1e-9), default=None)
