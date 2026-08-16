"""
Unit Tests for PEPAR-Net 7-Term Master Multi-Physics Loss Function
"""

import pytest
import torch

from pepar_net.losses.master_loss import MasterPhysicsLoss


def test_master_physics_loss_computation_and_gradients():
    criterion = MasterPhysicsLoss()

    pred = torch.rand(2, 1, 64, 64, requires_grad=True)
    target = torch.rand(2, 1, 64, 64)
    sem_input = torch.rand(2, 1, 64, 64)
    kinetic_map = torch.rand(2, 1, 64, 64, requires_grad=True)

    outputs = {
        "restored": pred,
        "kinetic_energy_map": kinetic_map,
    }

    loss_dict = criterion(outputs, target, sem_input)

    # Check that all 7 components are computed
    assert "total_loss" in loss_dict
    assert "charbonnier_loss" in loss_dict
    assert "sobel_loss" in loss_dict
    assert "ssim_loss" in loss_dict
    assert "fft_loss" in loss_dict
    assert "ler_loss" in loss_dict
    assert "scatter_physics_loss" in loss_dict
    assert "energy_inversion_loss" in loss_dict

    total_loss = loss_dict["total_loss"]
    assert total_loss.item() > 0.0
    assert not torch.isnan(total_loss)

    # Verify backpropagation
    total_loss.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any()
