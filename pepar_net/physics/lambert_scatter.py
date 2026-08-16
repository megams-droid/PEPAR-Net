"""
PEPAR-Net: Physics-Informed Electron Path Alignment and Restoration Network
Lambertian Angular Scattering and 3D Trench Secondary Electron Dispersion
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LambertianScatteringModel(nn.Module):
    """
    Differentiable Electron Angular Scattering and 3D High-Aspect-Ratio Trench Trap Model.
    Integrates:
      1. Lambert's Cosine Law for directional electron emission: I(θ) = I_0 * cos(θ)
      2. 3D Trench Trapping & Shadowing: Exponential secondary electron escape attenuation P_esc = exp(-γ * z / w)
      3. Inelastic kinetic energy dissipation.
    """

    def __init__(self, aspect_ratio_factor: float = 1.8, inelastic_loss_rate: float = 0.15):
        super().__init__()
        self.aspect_ratio_factor = aspect_ratio_factor
        self.inelastic_loss_rate = inelastic_loss_rate

    def compute_surface_normals(self, height_map: torch.Tensor, pixel_size_nm: float = 0.5) -> torch.Tensor:
        """
        Computes 3D surface normal unit vectors [Nx, Ny, Nz] from a wafer height map.
        Args:
            height_map: Tensor of shape (B, 1, H, W) in nanometers.
        Returns:
            normals: Tensor of shape (B, 3, H, W) where ||N|| = 1.
        """
        # Central difference gradients
        dz_dx = (torch.roll(height_map, shifts=-1, dims=-1) - torch.roll(height_map, shifts=1, dims=-1)) / (2.0 * pixel_size_nm)
        dz_dy = (torch.roll(height_map, shifts=-1, dims=-2) - torch.roll(height_map, shifts=1, dims=-2)) / (2.0 * pixel_size_nm)

        # Normal vector N = (-dz/dx, -dz/dy, 1.0) / sqrt(1 + (dz/dx)^2 + (dz/dy)^2)
        norm_factor = torch.sqrt(1.0 + dz_dx ** 2 + dz_dy ** 2 + 1e-8)
        nx = -dz_dx / norm_factor
        ny = -dz_dy / norm_factor
        nz = 1.0 / norm_factor

        return torch.cat([nx, ny, nz], dim=1)

    def compute_lambert_emission(self, normals: torch.Tensor, detector_dir: torch.Tensor = None) -> torch.Tensor:
        """
        Computes angular emission intensity according to Lambert's Law: I = I_0 * max(0, N · D)
        Args:
            normals: (B, 3, H, W)
            detector_dir: Unit vector to SEM detector (default top-down [0, 0, 1])
        Returns:
            emission_flux: (B, 1, H, W)
        """
        if detector_dir is None:
            # Standard top-down secondary electron detector
            detector_dir = torch.tensor([0.0, 0.0, 1.0], device=normals.device, dtype=normals.dtype).view(1, 3, 1, 1)

        # Dot product N · D
        cos_theta = torch.sum(normals * detector_dir, dim=1, keepdim=True)
        cos_theta = torch.clamp(cos_theta, min=0.05, max=1.0)
        return cos_theta

    def compute_trench_escape_probability(self, height_map: torch.Tensor, trench_width_nm: float = 10.0) -> torch.Tensor:
        """
        Calculates the escape probability of low-energy secondary electrons trapped in deep 3D trenches.
        Deep trenches (low height relative to top surface) suffer high recombination / absorption.
        """
        max_h = torch.amax(height_map, dim=(-2, -1), keepdim=True)
        depth = torch.clamp(max_h - height_map, min=0.0)

        # Escape probability: P_esc = exp(-aspect_ratio_factor * depth / trench_width)
        escape_prob = torch.exp(-self.aspect_ratio_factor * (depth / max(trench_width_nm, 1.0)))
        return escape_prob

    def forward_scatter_simulation(self, wafer_truth: torch.Tensor, height_map: torch.Tensor = None) -> torch.Tensor:
        """
        Forward SEM physics simulation combining Lambertian scatter and trench attenuation.
        """
        if height_map is None:
            # Estimate height map proportionally from structural intensity
            height_map = wafer_truth * 40.0  # e.g., 40nm tall structures

        normals = self.compute_surface_normals(height_map)
        lambert_flux = self.compute_lambert_emission(normals)
        escape_prob = self.compute_trench_escape_probability(height_map)

        # Degraded signal before sensor noise
        degraded = wafer_truth * lambert_flux * escape_prob
        return degraded
