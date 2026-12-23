"""Stage 2 position training: what an epoch is made of, and the optimizer's rates."""

import random
from pathlib import Path

import pytest
from torch import nn

from scripts.position.train import Located, TrainConfig, epoch_items, make_optimizer, planned_items


def _config(**changes) -> TrainConfig:
    return TrainConfig(init=Path("x"), run_name="test", **changes)


def _items(source: str, n: int) -> list[dict]:
    return [{"source": source, "i": i} for i in range(n)]


def test_an_epoch_keeps_the_fixed_sources_and_samples_the_rest():
    tr = {
        "chesscam": _items("chesscam", 3),
        "yunker_pos": _items("yunker_pos", 20),
        "yunker_crops": _items("yunker_crops", 20),
        "extra_crops": _items("extra_crops", 20),
    }
    cfg = _config(yunker_per_epoch=5, crops_per_epoch=8)
    items = epoch_items(tr, cfg, random.Random(0))
    counts = {source: sum(x["source"] == source for x in items) for source in tr}
    assert counts == {"chesscam": 3, "yunker_pos": 5, "yunker_crops": 4, "extra_crops": 4}
    assert len(items) == planned_items(tr, cfg)
    assert items == epoch_items(tr, cfg, random.Random(0))


class _Recognizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder, self.memory_proj, self.head = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 13)
        self.norm = nn.LayerNorm(4)


@pytest.mark.parametrize(("unfreeze", "rates"), [(False, [1e-4, 1e-3]), (True, [1e-4, 1e-3, 1e-5])])
def test_the_encoder_trains_only_when_unfrozen(unfreeze, rates):
    model = Located(_Recognizer())
    model.set_encoder_trainable(unfreeze)
    opt, sched = make_optimizer(model, _config(), lr_scale=1.0, total_steps=1000)
    assert [g["initial_lr"] for g in opt.param_groups] == pytest.approx(rates)
    assert sum(len(g["params"]) for g in opt.param_groups) == sum(p.requires_grad for p in model.parameters())
    assert sched.get_last_lr() == [0.0] * len(rates)
