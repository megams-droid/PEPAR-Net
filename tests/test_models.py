"""
Unit Tests for PEPAR-Net Neural Network Architecture
"""

import pytest
import torch

from pepar_net.models.eaim import EnergyAwareInversionModule
from pepar_net.models.edcn import ElectrostaticDeflectionCorrectionNetwork
from pepar_net.models.dse_frm import DepthSensitiveEdgeFeatureRecoveryModule
from pepar_net.models.ray_tracing_layer import DifferentiableRayTracingLayer
from pepar_net.models.pepar_net_model import PEPARNet


def test_eaim_module():
    module = EnergyAwareInversionModule(in_channels=1, base_channels=16)
    x = torch.rand(2, 1, 64, 64)
    restored, kinetic_map = module(x)

    assert restored.shape == (2, 1, 64, 64)
    assert kinetic_map.shape == (2, 1, 64, 64)
    assert not torch.isnan(restored).any()
    assert (kinetic_map >= 0.0).all() and (kinetic_map <= 1.0).all()


def test_edcn_module():
    module = ElectrostaticDeflectionCorrectionNetwork(in_channels=1, base_channels=16, pixel_size_nm=0.5)
    x = torch.rand(2, 1, 64, 64)
    unwarped, charge_density, inverse_flow = module(x)

    assert unwarped.shape == (2, 1, 64, 64)
    assert charge_density.shape == (2, 1, 64, 64)
    assert inverse_flow.shape == (2, 2, 64, 64)
    assert not torch.isnan(unwarped).any()


def test_dse_frm_module():
    module = DepthSensitiveEdgeFeatureRecoveryModule(in_channels=1, base_channels=16)
    x = torch.rand(2, 1, 64, 64)
    recovered = module(x)

    assert recovered.shape == (2, 1, 64, 64)
    assert not torch.isnan(recovered).any()


def test_ray_tracing_layer():
    layer = DifferentiableRayTracingLayer(step_size_nm=0.5, max_steps=4)
    feat = torch.rand(2, 16, 64, 64)
    flow = torch.zeros(2, 2, 64, 64)
    aligned = layer(feat, flow)

    assert aligned.shape == (2, 16, 64, 64)
    assert not torch.isnan(aligned).any()


def test_pepar_net_master_model():
    model = PEPARNet(in_channels=1, base_channels=16, pixel_size_nm=0.5)
    x = torch.rand(2, 1, 64, 64)
    out = model(x)

    assert "restored" in out
    assert "kinetic_energy_map" in out
    assert "charge_density" in out
    assert "inverse_flow" in out
    assert "height_map" in out
    assert "trust_map" in out

    assert out["restored"].shape == (2, 1, 64, 64)
    assert out["height_map"].shape == (2, 1, 64, 64)
    assert out["trust_map"].shape == (2, 1, 64, 64)
    assert not torch.isnan(out["restored"]).any()
