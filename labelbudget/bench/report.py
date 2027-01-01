"""Turn the CSV files of one experiment into RESULTS.md: python bench/report.py results"""
import collections, csv, pathlib, platform, statistics as st, subprocess, sys

import numpy as np

from labelbudget.stats import first_to_reach, paired_interval

ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGETS = (0.80, 0.90, 0.95, 0.97)
NAMES = {"pixels": "Linear on pixels", "probe_untrained": "Linear on untrained transformer", "cnn": "CNN", "vit": "Transformer from scratch", "finetune": "Transformer, pretrained and fine-tuned", "probe": "Linear on pretrained transformer"}


def read(path):
    with open(path, newline="") as f: return list(csv.DictReader(f))


def table(head, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)]


def spread(values, scale=100, digits=1):
    sd = st.stdev(values) if len(values) > 1 else 0
    return f"{st.mean(values) * scale:.{digits}f} ± {sd * scale:.{digits}f}"


def difference(a, b):
    mean, low, high = (100 * v for v in paired_interval(a, b))
    return f"{mean:+.1f} ({low:+.1f} to {high:+.1f})", int(low > 0) - int(high < 0)


def chip():
    if sys.platform != "darwin": return platform.processor() or platform.machine()
    return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()


def render(folder):
    runs, info = read(folder / "runs.csv"), read(folder / "experiment.csv")[0]
    guesses = {g["run"]: g for g in read(folder / "predictions.csv")}
    group = collections.defaultdict(list)
    for r in sorted(runs, key=lambda r: int(r["seed"])):
        g = guesses[r["run"]]
        r["correct"] = np.array(list(g["truth"])) == np.array(list(g["predicted"]))
        group[r["method"], r["position"], r["mask"], int(r["labels"])].append(r)
    position, mask = next((r["position"], r["mask"]) for r in runs if r["method"] == "finetune")
    setting = {m: ("" if m in ("pixels", "cnn") else position, mask if m in ("finetune", "probe") else "") for m in NAMES}
    budgets = sorted({k[3] for k in group if k[0] == "cnn"})
    share = {int(r["labels"]): f"{float(r['budget']):.0%}" for r in runs}
    seeds, images = len({r["seed"] for r in runs}), len(runs[0]["correct"])
    def values(method, n, field, p=None, m=None):
        base_p, base_m = setting[method]
        return [float(r[field]) for r in group[method, p or base_p, m or base_m, n]]
    def correct(method, n, p=None, m=None):
        base_p, base_m = setting[method]
        return [r["correct"] for r in group[method, p or base_p, m or base_m, n]]

    out = [f"# Measured results\n\n{chip()}, {platform.system()} {platform.release()}, Python {platform.python_version()}, torch {info['torch']}, CPU only. Made by `uv run python -m labelbudget.run configs/{info['config']}` ({info['seconds']} s with {info['processes']} processes) and `uv run python bench/report.py`.",
           f"\n{seeds} seeds. Each seed has its own split, label order and initial weights, and {images} test images. Entries are mean ± standard deviation over seeds, in percent."]
    for title, field in (("Test accuracy", "test_accuracy"), ("Test macro-F1", "macro_f1")):
        out += [f"\n## {title}\n", *table(["Labels"] + [f"{n:,} ({share[n]})" for n in budgets], [[NAMES[m]] + [spread(values(m, n, field)) for n in budgets] for m in NAMES])]
    best = [max(NAMES, key=lambda m: st.mean(values(m, n, "test_accuracy"))) for n in budgets]
    out.append("\nHighest mean accuracy at each budget: " + "; ".join(f"{n:,} labels, {NAMES[m]}" for n, m in zip(budgets, best)) + ".")

    out.append(f"\n## Labels needed\n\nSmallest budget tried whose mean test accuracy reaches the target, with the number of seeds that reach it on their own. The true number lies somewhere between this budget and the one before it.\n")
    rows = []
    for m in NAMES:
        acc, row = {n: values(m, n, "test_accuracy") for n in budgets}, [NAMES[m]]
        for t in TARGETS:
            n = first_to_reach(t, acc)
            row.append("not reached" if n is None else f"{n:,} ({sum(v >= t for v in acc[n])} of {seeds} seeds)")
        rows.append(row)
    out += table(["Target"] + [f"{t:.0%}" for t in TARGETS], rows)

    out.append("\n## Does pretraining help the transformer?\n\nDifference in test accuracy from the transformer trained from scratch, in percentage points, on the same images with the same labels. The 95% interval comes from 10,000 bootstrap draws over seeds and over test images within a seed. With so few seeds these intervals are likely too narrow, and they are not adjusted for the number of comparisons.\n")
    rows, verdict = [], collections.defaultdict(list)
    for n in budgets:
        row = [f"{n:,} ({share[n]})"]
        for m in ("finetune", "probe"):
            text, sign = difference(correct(m, n), correct("vit", n))
            row.append(text)
            verdict[m, sign].append(f"{n:,}")
        rows.append(row)
    out += table(["Labels", "Fine-tuned", "Linear on frozen encoder"], rows)
    for m, name in (("finetune", "Fine-tuning"), ("probe", "The linear probe")):
        said = [f"{word} at {', '.join(verdict[m, s])} labels" for s, word in ((1, "better than scratch"), (-1, "worse than scratch"), (0, "not separable from scratch")) if verdict[m, s]]
        out.append(f"\n{name}: " + "; ".join(said) + ".")

    some = sorted({k[3] for k in group if k[0] == "finetune" and k[2] != mask})
    masks = sorted({k[2] for k in group if k[0] == "finetune"}, key=float)
    head = [f"{n:,} labels" for n in some]
    out += ["\n## Mask ratio\n\nShare of patches hidden during pretraining. Test accuracy.\n",
            *table(["Hidden", "Method"] + head, [[f"{float(x):.0%}", NAMES[m]] + [spread(values(m, n, "test_accuracy", m=x)) for n in some] for m in ("finetune", "probe") for x in masks])]
    places = [position] + sorted({k[1] for k in group if k[0] == "vit"} - {position})
    out += ["\n## Positional encoding\n\nThe encoder's own encoding. The pretraining decoder always gets fixed sine and cosine positions, because without them it could not know which patch to fill in. Test accuracy.\n",
            *table(["Encoding", "Method"] + head, [[p, NAMES[m]] + [spread(values(m, n, "test_accuracy", p=p)) for n in some] for m in ("vit", "finetune", "probe") for p in places])]

    pre = collections.defaultdict(list)
    for r in read(folder / "pretraining.csv"): pre[r["position"], r["mask"]].append(r)
    out += ["\n## Reconstruction\n\nMean squared error on hidden patches of validation images, pixels scaled from -1 to 1. Guessing the mean training image is the reference; it is scored on all patches.\n",
            *table(["Encoding", "Hidden", "Error", "Mean image", "Epoch kept"], [[p, f"{float(x):.0%}"] + [spread([float(r[f]) for r in v], 1, 3) for f in ("val_mse", "mean_image_mse")] + [f"{min(int(r['epoch']) for r in v)} to {max(int(r['epoch']) for r in v)}"] for (p, x), v in pre.items()])]
    out += ["\n## Size and speed\n\nMedian of 200 forward passes, one CPU thread.\n",
            *table(["Model", "Parameters", "One image", "Batch of 256"], [[{"cnn": "CNN", "vit": "Transformer", "pixels": "Linear on pixels"}[r["model"]], f"{int(r['parameters']):,}", f"{float(r['ms_batch_1']):.3f} ms", f"{float(r['ms_batch_256']):.2f} ms"] for r in read(folder / "models.csv")])]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    text = render(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results")
    (ROOT / "RESULTS.md").write_text(text)
    print(text)
