import torch

from presnn.losses import soft_halting_cost


def test_soft_halting_cost_rewards_earlier_correct_margin():
    target = torch.tensor([0])
    early = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [3.0, 0.0], [3.0, 0.0], [3.0, 0.0]]])
    late = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [0.0, 3.0], [0.0, 3.0], [3.0, 0.0]]])
    assert soft_halting_cost(early, target, start_step=2) < soft_halting_cost(late, target, start_step=2)


def test_soft_halting_cost_has_gradients():
    logits = torch.randn(2, 8, 4, requires_grad=True)
    target = torch.tensor([1, 3])
    loss = soft_halting_cost(logits, target, start_step=2, margin_center=0.0, temperature=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


