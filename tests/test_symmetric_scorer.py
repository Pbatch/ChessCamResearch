"""Unit tests for SymmetricSquareScorer, candidate packing, and weight export."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import chess
import numpy as np
import torch

from scripts.tracking_benchmark.candidates import build_candidates, in_move_mask
from scripts.tracking_benchmark.export_symmetric_weights import export_weights
from scripts.tracking_benchmark.streaming_symmetric import frame_drop_seed
from scripts.tracking_benchmark.symmetric_model import SymmetricSquareScorer


def test_build_candidates_start_and_behind() -> None:
    start = chess.Board()
    pc0 = build_candidates(start, None)
    assert not pc0.has_behind
    assert len(pc0.sans) == 21  # root + 20 opening moves
    assert pc0.sans[0] is None
    assert pc0.kind[0] == 0
    assert (pc0.kind[1:] == 2).all()

    after_e4 = start.copy()
    after_e4.push_san("e4")
    pc1 = build_candidates(after_e4, start)
    assert pc1.has_behind
    assert pc1.sans[0] is None and pc1.kind[0] == 0
    assert pc1.sans[1] is None and pc1.kind[1] == 1
    assert len(pc1.sans) == 22  # root + behind + 20 replies

    mask = in_move_mask(pc1)
    assert mask.shape == (len(pc1.sans), 64)
    assert not mask[0].any()  # root changes 0 squares
    assert mask[1].sum() == 2  # behind reverses e2-e4 (2 squares)


def test_build_candidates_includes_all_promotions_and_castling() -> None:
    # Pawn on a7 can promote to Q, R, B, N; white can castle kingside
    board = chess.Board("4k3/P7/8/8/8/8/8/4K2R w K - 0 1")
    pc = build_candidates(board, None)
    promos = [s for s in pc.sans if s is not None and "=" in s]
    assert promos == ["a8=Q+", "a8=R+", "a8=B", "a8=N"]

    castle_idx = pc.sans.index("O-O")
    assert pc.count[castle_idx] == 4.0
    assert pc.is_special[castle_idx] == 1.0
    assert in_move_mask(pc)[castle_idx].sum() == 4


def test_symmetric_scorer_streaming_parity_and_param_count() -> None:
    torch.manual_seed(0)
    model = SymmetricSquareScorer(use_dt=True).eval()
    assert sum(p.numel() for p in model.parameters()) == 5_357

    probs = torch.softmax(torch.randn(1, 5, 64, 13), dim=-1)
    dt = torch.tensor([[0.25, 0.5, 0.25, 0.75, 0.25]])

    with torch.no_grad():
        h_full, _ = model.encode_cells(probs, dt=dt)

        h_prev = None
        step_outs = []
        for t in range(5):
            h_t, h_prev = model.encode_cells(probs[:, t : t + 1], h_prev=h_prev, dt=dt[:, t : t + 1])
            step_outs.append(h_t)
        h_stream = torch.cat(step_outs, dim=1)

    assert torch.allclose(h_full, h_stream, atol=1e-6)


def test_symmetric_scorer_piece_class_invariance() -> None:
    torch.manual_seed(1)
    model = SymmetricSquareScorer(use_dt=True).eval()
    pc = build_candidates(chess.Board(), None)
    im = in_move_mask(pc)

    probs = torch.softmax(torch.randn(1, 3, 64, 13), dim=-1)
    dt = torch.full((1, 3), 0.25)

    # Permute non-empty piece classes (1..12), keeping class 0 (empty) fixed
    perm = torch.tensor([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], dtype=torch.long)
    inv_perm = torch.argsort(perm)

    root = torch.from_numpy(pc.root)[None]
    sq = torch.from_numpy(pc.sq)[None]
    lbl = torch.from_numpy(pc.lbl)[None]
    valid = torch.from_numpy(pc.valid)[None]
    in_move = torch.from_numpy(im)[None]
    count = torch.from_numpy(pc.count)[None]
    kind = torch.from_numpy(pc.kind)[None]
    is_special = torch.from_numpy(pc.is_special)[None]

    with torch.no_grad():
        h1, _ = model.encode_cells(probs, dt=dt)
        logits1 = model.score_candidates(probs, h1, root, sq, lbl, valid, in_move, count, kind, is_special)

        probs_p = probs[..., inv_perm]
        h2, _ = model.encode_cells(probs_p, dt=dt)
        logits2 = model.score_candidates(
            probs_p, h2, perm[root], sq, perm[lbl], valid, in_move, count, kind, is_special
        )

    assert logits1.shape == (1, 3, len(pc.sans))
    assert torch.allclose(logits1, logits2, atol=1e-5)


def test_export_symmetric_weights_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(2)
    model = SymmetricSquareScorer(use_dt=True).eval()
    ckpt = tmp_path / "sym_dt.pt"
    out = tmp_path / "sym_dt.json"
    torch.save(model.state_dict(), ckpt)

    export_weights(ckpt, out, tau=0.95, hold=0)
    payload = json.loads(out.read_text())
    assert payload["format"] == "symmetric_square_scorer_v1"
    assert payload["use_dt"] is True
    assert payload["default_tau"] == 0.95
    assert payload["default_hold"] == 0
    assert payload["total_params"] == 5_357

    sd = model.state_dict()
    assert set(payload["tensors"].keys()) == set(sd.keys())
    for name, tensor in sd.items():
        meta = payload["tensors"][name]
        decoded = np.frombuffer(base64.b64decode(meta["data_b64"]), dtype="<f4").reshape(meta["shape"])
        np.testing.assert_allclose(decoded, tensor.numpy(), atol=0)


def test_frame_drop_seed_is_the_same_in_every_process() -> None:
    # Pinned, since a salted hash would only differ between processes
    assert frame_drop_seed("yunker", "game1") == 3901656239
    assert frame_drop_seed("yunker", "game2") != frame_drop_seed("yunker", "game1")
