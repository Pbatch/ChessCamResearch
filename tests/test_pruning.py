"""scripts/pruning: a pruned model's checkpoint rebuilds the same model"""

import json
import sys

import torch

from camera_chess.chessqueries.models.checkpoint import load_safetensors_model
from scripts.position.train import build_model
from scripts.pruning import distill, to_safetensors
from tests.checkpoints import CNN, write_checkpoint


def test_a_pruned_model_survives_the_export_to_safetensors(tmp_path, monkeypatch):
    base, located, output = tmp_path / "base.safetensors", tmp_path / "located_ep0.pt", tmp_path / "pruned.safetensors"
    write_checkpoint(base, CNN, fpn_fuse=True)
    model = build_model(base, device="cpu")[0].eval()
    unpruned = tmp_path / "unpruned.pt"
    torch.save(model.state_dict(), unpruned)
    x = torch.rand(2, 3, 64, 64)

    blocks = distill.target_blocks(model.rec.encoder, distill.parse_prune("2=0.25"))
    widths = distill.prune_hidden(model, blocks, distill.hidden_importance(model, blocks, [x]))
    assert widths and all(kept < before and kept % 8 == 0 for before, kept in widths.values())
    model.rec.encoder.blocks[2][1] = torch.nn.Identity()
    widths.pop("2.1")
    torch.save(model.state_dict(), located)
    (tmp_path / "slim.json").write_text(json.dumps({"drop": ["2.1"], "pruned_widths": widths}))

    monkeypatch.setattr(sys, "argv", ["to_safetensors.py", str(base), str(located), str(output)])
    to_safetensors.main()
    with torch.no_grad():
        torch.testing.assert_close(load_safetensors_model(output)(x), model.rec(x))
        reloaded = distill.load_slim(str(base), str(unpruned), tmp_path, located.name, device="cpu")
        torch.testing.assert_close(reloaded(x), model(x))
