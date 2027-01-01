"""Run an experiment described by a TOML file: python -m labelbudget.run configs/full.toml --out results"""
import argparse, concurrent.futures, copy, csv, multiprocessing, pathlib, statistics, time, tomllib

import torch
from sklearn.metrics import f1_score
from torch import nn

from . import models, train
from .data import Data

WORKERS = 5  # one process and one thread per seed


def probe_features(encoder, data):
    """A function from images to frozen features, scaled with the unlabelled training images."""
    encoder = copy.deepcopy(encoder)
    def raw(x): return train.predict(encoder, x).mean(1)
    f = raw(data.x)
    mean, std = f.mean(0), f.std(0) + 1e-6
    return lambda x: (raw(x) - mean) / std


def run_seed(seed, cfg):
    """Train every model for one seed, then read the test set once and score them all."""
    torch.set_num_threads(1)
    data, trained, pre = Data(seed), [], []
    vit, t = cfg["vit"], cfg["train"]

    def fit(method, share, build, lrs, view=lambda x: x, position="", mask=""):
        i = data.budget(share)
        def seeded():
            torch.manual_seed(seed)
            return build()
        model, (acc, _), step, lr = train.fit_best_lr(seeded, lrs, view(data.x[i]), data.y[i], view(data.x_val), data.y_val, t, seed)
        row = dict(seed=seed, method=method, position=position, mask=mask, budget=share, labels=len(i), lr=lr, steps=step, val_accuracy=round(acc, 6))
        trained.append((row, model, view))

    def scratch(position, budgets):
        for b in budgets: fit("vit", b, lambda: models.ViT(**vit, position=position), t["lr"], position=position)

    def pretrained(position, mask, budgets):
        torch.manual_seed(seed)
        encoder, loss, epoch = train.pretrain(models.Encoder(**vit, position=position), data.x, data.x_val, mask, vit, cfg["pretrain"], seed)
        flat = (data.x_val - data.x.mean(0)).square().mean().item()
        pre.append(dict(seed=seed, position=position, mask=mask, epoch=epoch, val_mse=round(loss, 6), mean_image_mse=round(flat, 6)))
        def start():
            model = models.ViT(**vit, position=position)
            model.encoder.load_state_dict(encoder.state_dict())
            return model
        view = probe_features(encoder, data)
        for b in budgets:
            fit("finetune", b, start, t["lr"], position=position, mask=mask)
            fit("probe", b, lambda: nn.Linear(vit["dim"], 10), t["probe_lr"], view, position, mask)

    position, mask, a = cfg["position"], cfg["mask"], cfg["ablation"]
    torch.manual_seed(seed)
    untrained = probe_features(models.Encoder(**vit, position=position), data)
    for b in cfg["budgets"]:
        fit("pixels", b, lambda: nn.Linear(64, 10), t["probe_lr"], lambda x: x.flatten(1))
        fit("probe_untrained", b, lambda: nn.Linear(vit["dim"], 10), t["probe_lr"], untrained, position)
        fit("cnn", b, models.CNN, t["lr"])
    scratch(position, cfg["budgets"])
    pretrained(position, mask, cfg["budgets"])
    for m in a["masks"]: pretrained(position, m, a["budgets"])
    for p in a["positions"]:
        scratch(p, a["budgets"])
        pretrained(p, mask, a["budgets"])

    x, y = data.open_test()
    rows = []
    for row, model, view in trained:
        guess = train.predict(model, view(x)).argmax(1)
        text = lambda v: "".join(map(str, v.tolist()))
        rows.append(row | dict(test_accuracy=round((guess == y).float().mean().item(), 6), macro_f1=round(f1_score(y, guess, average="macro"), 6), truth=text(y), predicted=text(guess)))
    return rows, pre


def describe(cfg):
    """Parameter counts and single-thread CPU time, measured with nothing else running here."""
    torch.set_num_threads(1)
    vit = models.ViT(**cfg["vit"], position=cfg["position"])
    rows = []
    for name, model in (("cnn", models.CNN()), ("vit", vit), ("pixels", nn.Sequential(nn.Flatten(), nn.Linear(64, 10)))):
        row = dict(model=name, parameters=sum(p.numel() for p in model.parameters()))
        for batch in (1, 256):
            x, times = torch.zeros(batch, 1, 8, 8), []
            for _ in range(220):
                start = time.perf_counter()
                train.predict(model, x)
                times.append(time.perf_counter() - start)
            row[f"ms_batch_{batch}"] = round(statistics.median(times[20:]) * 1000, 4)
        rows.append(row)
    return rows


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("config", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path, default="results")
    args = p.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn")) as pool:
        done = list(pool.map(run_seed, cfg["seeds"], [cfg] * len(cfg["seeds"])))
    seconds = time.perf_counter() - start
    runs = [dict(run=n) | r for n, r in enumerate(r for rows, _ in done for r in rows)]
    guesses = [{k: r["run"] if k == "run" else r.pop(k) for k in ("run", "truth", "predicted")} for r in runs]
    write(args.out / "runs.csv", runs)
    write(args.out / "predictions.csv", guesses)  # one digit per test image
    write(args.out / "pretraining.csv", [r for _, pre in done for r in pre])
    write(args.out / "models.csv", describe(cfg))
    write(args.out / "experiment.csv", [dict(config=args.config.name, seconds=round(seconds), processes=min(WORKERS, len(cfg["seeds"])), torch=torch.__version__)])
    print(f"{args.config.name}: {seconds:.0f} s, results in {args.out}/")


if __name__ == "__main__":
    main()
