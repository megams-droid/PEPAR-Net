"""
Unit Tests for PEPAR-Net Physics Solvers and Forward SEM Simulation
"""

import numpy as np
import pytest
import torch

from pepar_net.physics.maxwell_solver import MaxwellElectrostaticSolver, MATERIAL_PERMITTIVITY
from pepar_net.physics.lambert_scatter import LambertianScatteringModel
from pepar_net.physics.synthetic_sem_generator import SyntheticSEMGenerator


def test_maxwell_electrostatic_solver():
    solver = MaxwellElectrostaticSolver(pixel_size_nm=0.5, beam_energy_kev=1.0, material="sio2")
    assert solver.eps_r == MATERIAL_PERMITTIVITY["sio2"]

    # Test charge density input
    charge_density = torch.zeros(1, 1, 64, 64)
    charge_density[:, :, 28:36, 28:36] = 1e-4  # localized charge patch

    potential = solver.solve_poisson_fft(charge_density)
    assert potential.shape == (1, 1, 64, 64)
    assert not torch.isnan(potential).any()

    # Electric field computation
    e_field = solver.compute_electric_field(potential)
    assert e_field.shape == (1, 2, 64, 64)
    assert not torch.isnan(e_field).any()

    # Lateral deflection flow field computation
    deflection = solver.compute_deflection_field(charge_density)
    assert deflection.shape == (1, 2, 64, 64)
    assert not torch.isnan(deflection).any()


def test_lambertian_scattering_model():
    model = LambertianScatteringModel(aspect_ratio_factor=1.8)
    height_map = torch.ones(1, 1, 64, 64) * 20.0
    height_map[:, :, 20:44, 20:44] = 0.0  # 3D trench

    normals = model.compute_surface_normals(height_map, pixel_size_nm=0.5)
    assert normals.shape == (1, 3, 64, 64)
    # Check unit normal vectors ||N|| approx 1.0
    norm_len = torch.sqrt(torch.sum(normals ** 2, dim=1))
    assert torch.allclose(norm_len, torch.ones_like(norm_len), atol=1e-3)

    emission = model.compute_lambert_emission(normals)
    assert emission.shape == (1, 1, 64, 64)
    assert (emission >= 0.0).all() and (emission <= 1.0).all()

    escape_prob = model.compute_trench_escape_probability(height_map, trench_width_nm=10.0)
    assert escape_prob.shape == (1, 1, 64, 64)
    # Trench bottom should have lower escape probability than top surface
    assert escape_prob[:, :, 30, 30].item() < escape_prob[:, :, 10, 10].item()


def test_synthetic_sem_generator():
    gen = SyntheticSEMGenerator(img_size=64, pixel_size_nm=0.5)

    for pattern in ["gaafet", "finfet", "euv_lines", "contact_vias"]:
        pat = gen.generate_pattern(pattern)
        assert pat.shape == (64, 64)
        assert pat.max() <= 1.0 and pat.min() >= 0.0

    for defect in ["line_fracture", "line_bridging", "cd_thinning", "trench_void", "particle"]:
        sample = gen.generate_synthetic_sample(pattern_type="gaafet", defect_type=defect)
        assert sample["gt"].shape == (1, 1, 64, 64)
        assert sample["degraded"].shape == (1, 1, 64, 64)
        assert sample["defect_info"]["type"] != "none"
        assert not torch.isnan(sample["degraded"]).any()
