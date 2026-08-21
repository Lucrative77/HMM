from __future__ import annotations

import torch

from hmm.models.domain_discriminator import gradient_reverse


def test_grl_reverses_gradient_direction() -> None:
    value = torch.tensor([1.0, -2.0], requires_grad=True)
    loss = gradient_reverse(value, 0.5).sum()
    loss.backward()
    assert torch.allclose(value.grad, torch.tensor([-0.5, -0.5]))