import copy, pathlib, sys, tomllib

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from labelbudget import models, run, stats, train
from labelbudget.data import Data

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import report

BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.25, 1.0)
VIT = dict(dim=32, depth=2, heads=4)


@pytest.fixture(autouse=True)
def fixed():
    torch.set_num_threads(1)
    torch.manual_seed(0)


# Data

@pytest.mark.parametrize("seed", range(5))
def test_splits_share_no_image_and_cover_everything(seed):
    d = Data(seed)
    assert sorted(np.concatenate(d.rows)) == list(range(1797))
    x_test, _ = d.open_test()
    images = [{bytes(i.numpy()) for i in part} for part in (d.x, d.x_val, x_test)]
    assert sum(map(len, images)) == len(images[0] | images[1] | images[2]) == 1797  # compares pixels, not row numbers


@pytest.mark.parametrize("seed", range(5))
def test_splits_keep_the_share_of_each_digit(seed):
    d = Data(seed)
    whole = torch.cat([d.y, d.y_val, d.open_test()[1]]).bincount() / 1797
    for y in (d.y, d.y_val): assert (y.bincount() / len(y) - whole).abs().max() < 0.005


@pytest.mark.parametrize("seed", range(5))
def test_budgets_are_nested_and_balanced(seed):
    d = Data(seed)
    parts = [d.budget(b) for b in BUDGETS]
    for small, large in zip(parts, parts[1:]): assert set(small.tolist()) < set(large.tolist())
    for p in parts:
        assert len(set(p.tolist())) == len(p)
        counts = d.y[p].bincount(minlength=10)
        assert counts.min() >= 1
        if len(p) < len(d.y): assert counts.max() - counts.min() <= 1
    assert len(parts[-1]) == len(d.y)


def test_same_seed_same_data_and_other_seed_other_data():
    a, b, c = Data(3), Data(3), Data(4)
    assert all((i == j).all() for i, j in zip(a.rows, b.rows)) and torch.equal(a.budget(0.1), b.budget(0.1))
    assert not (a.rows[0] == c.rows[0]).all()


def test_the_test_set_opens_once():
    d = Data(0)
    d.open_test()
    with pytest.raises(RuntimeError): d.open_test()


# Models

def test_patches_hold_the_right_pixels():
    p = models.patches(torch.arange(64.0).reshape(1, 1, 8, 8))
    assert p[0, 0].tolist() == [0, 1, 8, 9]
    assert p[0, 5].tolist() == [18, 19, 26, 27]


def test_attention_matches_torch():
    layer, x = models.Attention(32, 4), torch.randn(3, 16, 32)
    q, k, v = layer.split_heads(x)
    want = layer.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(3, 16, 32))
    assert torch.allclose(layer(x), want, atol=1e-6)


def test_attention_with_separate_heads_matches_torch_module():
    """Checks the split into heads too, which the test above takes from the layer itself."""
    layer, ref = models.Attention(32, 4), torch.nn.MultiheadAttention(32, 4, batch_first=True)
    ref.in_proj_weight.data, ref.in_proj_bias.data = layer.qkv.weight.data, layer.qkv.bias.data
    ref.out_proj.load_state_dict(layer.out.state_dict())
    x = torch.randn(3, 16, 32)
    assert torch.allclose(layer(x), ref(x, x, x, need_weights=False)[0], atol=1e-6)


def test_fixed_positions_are_all_different():
    p = models.sincos(32)
    assert torch.cdist(p, p)[~torch.eye(16, dtype=bool)].min() > 0.1


@pytest.mark.parametrize("position", ["learned", "sincos", "none"])
def test_only_the_model_without_positions_ignores_patch_order(position):
    model = models.ViT(**VIT, position=position).eval()
    if position == "learned": model.encoder.position.data.normal_()
    x, order = torch.randn(4, 1, 8, 8), torch.randperm(16)
    mixed = models.patches(x)[:, order].reshape(4, 4, 4, 2, 2).transpose(2, 3).reshape(4, 1, 8, 8)
    assert torch.equal(models.patches(mixed), models.patches(x)[:, order])
    assert torch.allclose(model(x), model(mixed), atol=1e-5) == (position == "none")


def test_encoder_never_sees_hidden_patches():
    enc, x, keep = models.Encoder(**VIT, position="learned"), torch.randn(2, 1, 8, 8), torch.tensor([[0, 1], [0, 1]])
    y = x.clone()
    y[:, :, 2:] = 9  # everything below the first row of patches
    assert torch.equal(enc(x, keep), enc(y, keep))
    assert enc(x, keep).shape == (2, 2, 32)


# Training

def test_pretraining_beats_the_mean_image_and_uses_no_labels():
    d = Data(0)
    del d.y, d.y_val
    _, loss, _ = train.pretrain(models.Encoder(**VIT, position="learned"), d.x, d.x_val, 0.5, VIT, dict(epochs=60, batch=64, lr=3e-3), 0)
    assert loss < 0.7 * (d.x_val - d.x.mean(0)).square().mean()


def test_training_learns_and_repeats_exactly():
    d, cfg = Data(0), dict(max_steps=100, batch=64, eval_every=10, patience=10)
    i, out = d.budget(0.25), []
    for _ in range(2):
        torch.manual_seed(0)
        model, (accuracy, _), _ = train.fit(models.CNN(), d.x[i], d.y[i], d.x_val, d.y_val, 3e-3, cfg, 0)
        out.append(train.predict(model, d.x_val))
    assert accuracy > 0.8
    assert torch.equal(*out)


def test_training_returns_the_best_step_not_the_last():
    d, cfg = Data(0), dict(max_steps=60, batch=64, eval_every=10, patience=10)
    i = d.budget(0.05)
    model, (accuracy, _), _ = train.fit(models.CNN(), d.x[i], d.y[i], d.x_val, d.y_val, 3e-2, cfg, 0)
    assert (train.predict(model, d.x_val).argmax(1) == d.y_val).float().mean().item() == accuracy


def test_probe_leaves_the_encoder_unchanged():
    d, enc = Data(0), models.Encoder(**VIT, position="learned")
    before, view = copy.deepcopy(enc.state_dict()), run.probe_features(enc, d)
    train.fit(torch.nn.Linear(32, 10), view(d.x), d.y, view(d.x_val), d.y_val, 0.1, dict(max_steps=20, batch=64, eval_every=10, patience=5), 0)
    assert all(torch.equal(before[k], v) for k, v in enc.state_dict().items())


# Statistics and the whole pipeline

def test_bootstrap_interval():
    rng = np.random.default_rng(1)
    a, b = rng.random((5, 400)) < 0.9, rng.random((5, 400)) < 0.7
    mean, low, high = stats.paired_interval(a, b, 2000)
    assert low < mean < high and low > 0.1 and mean == pytest.approx(a.mean() - b.mean())
    assert stats.paired_interval(a, a, 100) == (0, 0, 0)


def test_smallest_budget_for_a_target():
    acc = {100: [0.9, 1.0], 10: [0.5, 0.7], 50: [0.9, 0.9]}
    assert stats.first_to_reach(0.9, acc) == 50
    assert stats.first_to_reach(0.6, acc) == 10
    assert stats.first_to_reach(0.99, acc) is None


def test_one_seed_reads_the_test_set_after_all_training(monkeypatch):
    events, fit, pretrain, open_test = [], train.fit, train.pretrain, Data.open_test
    monkeypatch.setattr(train, "fit", lambda *a: events.append("train") or fit(*a))
    monkeypatch.setattr(train, "pretrain", lambda *a: events.append("train") or pretrain(*a))
    monkeypatch.setattr(Data, "open_test", lambda self: events.append("test") or open_test(self))
    run.run_seed(0, tomllib.loads((ROOT / "configs/quick.toml").read_text()))
    assert events.count("test") == 1 and events[-1] == "test" and len(events) > 10


def test_runner_and_report(tmp_path):
    run.main([str(ROOT / "configs/quick.toml"), "--out", str(tmp_path)])
    text = report.render(tmp_path)
    assert "not reached" in text and "nan" not in text
    assert len(report.read(tmp_path / "runs.csv")) == len(report.read(tmp_path / "predictions.csv")) == 34
