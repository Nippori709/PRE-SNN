import torch

from presnn.losses import pre_loss
from presnn.models import PRESNN, build_model


CFG = {
    "input_length": 256,
    "num_steps": 4,
    "warmup_steps": 2,
    "dropout": 0.0,
}
LOSS_CFG = {
    "tws_power": 1.0,
    "lambda_halting": 0.015,
    "halting_start_step": 2,
    "halting_margin_center": 0.0,
    "halting_temperature": 0.5,
    "lambda_spike": 0.005,
}


def test_full_forward_and_backward():
    model = PRESNN(6, CFG)
    logits, aux = model(torch.randn(2, 2, 256))
    assert logits.shape == (2, 4, 6)
    assert aux["rates"].shape == (2, 4, 5)
    assert aux["counts"].shape == (2, 4, 5)
    assert set(aux) == {"rates", "counts"}

    loss, details = pre_loss(logits, aux, torch.tensor([0, 1]), LOSS_CFG)
    assert set(details) == {"loss", "tws", "halting", "spike_rate"}
    loss.backward()


def test_progressive_prefix_masks_future_samples():
    model = PRESNN(6, CFG)
    x = torch.ones(1, 2, 256)

    first = model._input_at(x, 0)
    assert torch.all(first[..., :64] == 1)
    assert torch.all(first[..., 64:] == 0)

    third = model._input_at(x, 2)
    assert torch.all(third[..., :192] == 1)
    assert torch.all(third[..., 192:] == 0)

    assert torch.equal(model._input_at(x, 3), x)


def test_forward_step_has_exactly_five_persistent_lif_states():
    model = PRESNN(6, CFG)
    x = torch.randn(2, 2, 256)

    logits, state, stats = model.forward_step(model._input_at(x, 0), None, step=0)
    assert logits.shape == (2, 6)
    assert len(state) == 5
    assert stats["rates"].shape == (2, 5)
    assert stats["counts"].shape == (2, 5)

    _, state2, _ = model.forward_step(model._input_at(x, 1), state, step=1)
    assert len(state2) == 5


def test_build_model_returns_current_backbone_only():
    model = build_model(6, CFG)
    assert type(model) is PRESNN
    assert model.hidden_dim == 128
    assert model.fc1.in_features == 32 * 16
    assert model.fc2.out_features == 6


def test_operation_profile_matches_final_backbone():
    model = PRESNN(6, {"input_length": 256, "num_steps": 8})
    profile = model.operation_profile()

    assert profile["input_macs"] == 256 * 16 * 2 * 3
    assert profile["event_macs"] == [
        128 * 32 * 16 * 3,
        64 * 32 * 32 * 3,
        32 * 32 * 32 * 3,
        32 * 16 * 128,
        128 * 6,
    ]
    assert profile["neurons"] == [
        16 * 256,
        32 * 128,
        32 * 64,
        32 * 32,
        128,
    ]


def test_dynamic_forward_forces_final_fallback():
    model = PRESNN(6, {"input_length": 256, "num_steps": 4, "warmup_steps": 2, "dropout": 0.0})
    x = torch.randn(3, 2, 256)
    out = model.dynamic_forward(x, {"confidence": 2.0})

    assert out["logits"].shape == (3, 6)
    assert out["exit_steps"].tolist() == [4, 4, 4]
    assert torch.all(out["input_macs"] == 4 * model.operation_profile()["input_macs"])
