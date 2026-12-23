"""ChessQueries model head-type contract (query decoder vs. the A1 linear ablation)."""

import pytest
import torch

from camera_chess.chessqueries.models.chessqueries_model import ChessQueriesModel, HeadType

pytestmark = pytest.mark.slow

# Randomly initialised and smaller than the default ViT-B, which is slow to build and to download
VIT = "vit_small_patch14_dinov2.lvd142m"
# 98 = 7*14, the smallest DINOv2 grid that still exercises the 8x8 pool.
_X = torch.randint(0, 256, (2, 3, 98, 98)).float() / 255.0


@pytest.mark.parametrize("head_type", list(HeadType))
def test_head_types_emit_board_logits(head_type):
    m = ChessQueriesModel(VIT, pretrained=False, freeze_encoder=True, head_type=head_type).eval()
    with torch.no_grad():
        out = m(_X)
        labels = m.predict_labels(_X)
    assert out.shape == (2, 64, 13)
    assert labels.shape == (2, 64)
    assert labels.min() >= 0 and labels.max() < 13


def test_linear_head_drops_query_decoder():
    # The A1 ablation must actually remove the queries + transformer decoder,
    # otherwise it is not testing "no query decoder".
    m = ChessQueriesModel(VIT, pretrained=False, freeze_encoder=True, head_type="linear")
    assert not hasattr(m, "decoder")
    assert not hasattr(m, "queries")
    q = ChessQueriesModel(VIT, pretrained=False, freeze_encoder=True, head_type="query")
    assert hasattr(q, "decoder") and hasattr(q, "queries")


def test_invalid_head_type_rejected():
    with pytest.raises(ValueError):
        ChessQueriesModel(head_type="bogus")


def test_head_type_accepts_checkpoint_strings():
    """Old checkpoints store head_type as a bare string in hparams; construction
    must normalize it to the enum."""
    m = ChessQueriesModel(VIT, pretrained=False, freeze_encoder=True, head_type="linear")
    assert m.head_type is HeadType.LINEAR


def test_forward_with_attention_matches_forward():
    m = ChessQueriesModel(VIT, pretrained=False, freeze_encoder=True).eval()
    with torch.no_grad():
        logits, weights = m.forward_with_attention(_X)
        torch.testing.assert_close(logits, m(_X))
    tokens = m.encoder.num_prefix_tokens + (98 // 14) ** 2
    assert weights.shape == (2, 64, tokens)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 64))


def test_forward_with_attention_needs_query_head():
    m = ChessQueriesModel(VIT, pretrained=False, freeze_encoder=True, head_type="linear")
    with pytest.raises(ValueError):
        m.forward_with_attention(_X)


CNN = "mobilenetv4_conv_small.e2400_r224_in1k"


def test_cnn_encoder_feeds_the_query_decoder():
    m = ChessQueriesModel(CNN, pretrained=False, freeze_encoder=False).eval()
    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        memory = m.encode(x)
        out = m(x)
    # Stride-16 (8x8) and stride-32 (4x4) maps, projected to one width
    assert memory.shape == (2, 64 + 16, m.level_emb.embedding_dim)
    assert out.shape == (2, 64, 13)


def test_cnn_memory_projection_trains_with_a_frozen_encoder():
    m = ChessQueriesModel(CNN, pretrained=False, freeze_encoder=True)
    m(torch.rand(1, 3, 64, 64)).sum().backward()
    assert m.memory_proj[0].weight.grad is not None
    assert all(p.grad is None for p in m.encoder.parameters())


def test_cnn_encoder_rejects_the_linear_head():
    with pytest.raises(ValueError, match="query head"):
        ChessQueriesModel(CNN, pretrained=False, head_type="linear")


def test_cnn_fpn_fuse_and_half_ffn():
    from camera_chess.chessqueries.train.lit import _spatial_attention_map

    m = ChessQueriesModel(
        CNN,
        pretrained=False,
        freeze_encoder=False,
        decoder_layers=3,
        decoder_ff_mult=2,
        fpn_fuse=True,
    ).eval()
    assert not hasattr(m, "level_emb")
    assert len(m.decoder.layers) == 3
    assert m.decoder.layers[0].linear1.out_features == 2 * 256
    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        memory = m.encode(x)
        logits, weights = m.forward_with_attention(x)
        torch.testing.assert_close(logits, m(x))
        attn_map = _spatial_attention_map(m, weights, size=8)
    # FPN fuses stride-32 into stride-16 (8x8 = 64 tokens, not 64 + 16)
    assert memory.shape == (2, 64, 256)
    assert weights.shape == (2, 64, 64)
    assert attn_map.shape == (2, 64, 8, 8)
    torch.testing.assert_close(attn_map.sum(dim=(-2, -1)), torch.ones(2, 64))


def test_vit_rejects_fpn_fuse():
    with pytest.raises(ValueError, match="CNN"):
        ChessQueriesModel(pretrained=False, fpn_fuse=True)
