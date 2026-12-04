"""Teacher distillation in LitChessQueriesModel."""

import copy

import torch

from camera_chess.chessqueries.train.lit import LitChessQueriesModel

CNN = "mobilenetv4_conv_small.e2400_r224_in1k"


def _lit(teacher=None) -> LitChessQueriesModel:
    return LitChessQueriesModel(encoder_name=CNN, freeze_encoder=False, teacher=teacher)


def test_teacher_stays_out_of_the_state_dict_and_hparams():
    student = _lit()
    lit = _lit(teacher=copy.deepcopy(student.model))
    assert set(lit.state_dict()) == set(student.state_dict())
    assert "teacher" not in lit.hparams
    assert all(not p.requires_grad for p in lit._teacher[0].parameters())


def test_distill_loss_is_zero_for_a_matching_teacher_and_trains_the_student():
    torch.manual_seed(0)
    lit = _lit().eval()  # eval so BatchNorm gives the student and its copy the same outputs
    lit._teacher.append(copy.deepcopy(lit.model).eval())
    x = torch.rand(2, 3, 64, 64)
    assert lit._distill_loss(lit(x), x).item() < 1e-6
    weight = lit._teacher[0].get_parameter("head.weight")
    weight.data.add_(torch.randn_like(weight))
    loss = lit._distill_loss(lit(x), x)
    assert loss.item() > 0
    loss.backward()
    assert lit.model.get_parameter("head.weight").grad is not None
    assert all(p.grad is None for p in lit._teacher[0].parameters())


def test_a_larger_teacher_sees_the_full_batch_and_the_student_a_shrunk_one():
    torch.manual_seed(0)
    lit = LitChessQueriesModel(encoder_name=CNN, freeze_encoder=False, student_resolution=64).eval()
    sizes = []
    teacher = copy.deepcopy(lit.model).eval()
    teacher.register_forward_pre_hook(lambda _, args: sizes.append(args[0].shape[-1]))
    lit.model.register_forward_pre_hook(lambda _, args: sizes.append(args[0].shape[-1]))
    lit._teacher.append(teacher)
    x = torch.rand(2, 3, 128, 128)
    loss = lit._distill_loss(lit(x), x)
    assert sizes == [64, 128]
    assert loss.item() >= 0


def test_distill_loss_accepts_bfloat16_teacher():
    torch.manual_seed(0)
    lit = _lit().eval()
    lit._teacher.append(copy.deepcopy(lit.model).to(dtype=torch.bfloat16).eval())
    x = torch.rand(2, 3, 64, 64)
    loss = lit._distill_loss(lit(x), x)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and loss.item() < 1e-2


def test_attn_distill_loss_zero_for_matching_teacher_and_trains_student():
    torch.manual_seed(0)
    lit = LitChessQueriesModel(encoder_name=CNN, freeze_encoder=False, attn_distill_weight=1.0).eval()
    lit._teacher.append(copy.deepcopy(lit.model).eval())
    x = torch.rand(2, 3, 64, 64)
    logits, weights = lit.model.forward_with_attention(x)
    logit_kl, attn_kl = lit._distill_with_attention(logits, weights, x)
    assert logit_kl.item() < 1e-5
    assert attn_kl.item() < 1e-5

    # Perturb teacher decoder so attention diverges; gradients flow to student decoder only
    p = lit._teacher[0].get_parameter("decoder.layers.3.multihead_attn.in_proj_weight")
    p.data.add_(torch.randn_like(p))
    logits, weights = lit.model.forward_with_attention(x)
    _, attn_kl = lit._distill_with_attention(logits, weights, x)
    assert attn_kl.item() > 0
    attn_kl.backward()
    assert lit.model.get_parameter("decoder.layers.3.multihead_attn.in_proj_weight").grad is not None
    assert all(tp.grad is None for tp in lit._teacher[0].parameters())


def test_attn_distill_handles_larger_bfloat16_teacher():
    torch.manual_seed(0)
    lit = LitChessQueriesModel(
        encoder_name=CNN, freeze_encoder=False, attn_distill_weight=1.0, student_resolution=64
    ).eval()
    lit._teacher.append(copy.deepcopy(lit.model).to(dtype=torch.bfloat16).eval())
    x = torch.rand(2, 3, 128, 128)
    logits, weights = lit.model.forward_with_attention(lit._resize_for_student(x))
    logit_kl, attn_kl = lit._distill_with_attention(logits, weights, x)
    assert logit_kl.dtype == torch.float32 and attn_kl.dtype == torch.float32
    assert torch.isfinite(logit_kl) and torch.isfinite(attn_kl) and attn_kl.item() >= 0
