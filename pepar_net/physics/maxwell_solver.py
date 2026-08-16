"""
PEPAR-Net: Physics-Informed Electron Path Alignment and Restoration Network
Maxwell Electrostatic Field and Deflection Solver
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Physical Constants (SI Units)
ELECTRON_CHARGE = 1.602176634e-19  # Coulombs (e)
ELECTRON_MASS = 9.1093837015e-31    # kg (m_e)
VACUUM_PERMITTIVITY = 8.8541878128e-12  # F/m (epsilon_0)

# Relative Permittivity Dictionary for Semiconductor Materials
MATERIAL_PERMITTIVITY = {
    "silicon": 11.7,
    "sio2": 3.9,
    "gan": 8.9,
    "hfo2": 25.0,
    "vacuum": 1.0,
    "copper": 1.0,
}


class MaxwellElectrostaticSolver(nn.Module):
    """
    Differentiable 2D/3D Electrostatic Field & Electron Trajectory Deflection Solver.
    Solves Poisson's equation for electrostatic potential:
        ∇²Φ(x, y) = -ρ(x, y) / (ε_0 * ε_r)
    and computes the lateral electron trajectory deflection vector field:
        D(x, y) = [Δx, Δy] induced by the accumulated charge repulsion.
    """

    def __init__(self, pixel_size_nm: float = 0.5, beam_energy_kev: float = 1.0, material: str = "sio2"):
        super().__init__()
        self.pixel_size_nm = pixel_size_nm
        self.beam_energy_kev = beam_energy_kev
        self.material = material.lower()
        self.eps_r = MATERIAL_PERMITTIVITY.get(self.material, 3.9)

        # Calculate primary electron velocity from kinetic energy: E_k = 0.5 * m * v^2
        energy_joules = beam_energy_kev * 1000.0 * ELECTRON_CHARGE
        self.electron_velocity = math.sqrt(2.0 * energy_joules / ELECTRON_MASS)

    def set_material(self, material_name: str):
        self.material = material_name.lower()
        self.eps_r = MATERIAL_PERMITTIVITY.get(self.material, 3.9)

    def solve_poisson_fft(self, charge_density: torch.Tensor) -> torch.Tensor:
        """
        Solves ∇²Φ = -ρ / (ε_0 * ε_r) using spectral FFT Green's function in 2D.
        Args:
            charge_density: Tensor of shape (B, 1, H, W) normalized or in Coulomb/m^2.
        Returns:
            potential_phi: Tensor of shape (B, 1, H, W) representing electrostatic potential in Volts.
        """
        B, C, H, W = charge_density.shape
        device = charge_density.device
        dtype = charge_density.dtype

        # Construct 2D frequency grid (wavenumbers kx, ky)
        kx = torch.fft.fftfreq(W, d=self.pixel_size_nm * 1e-9, device=device)
        ky = torch.fft.fftfreq(H, d=self.pixel_size_nm * 1e-9, device=device)
        Ky, Kx = torch.meshgrid(ky, kx, indexing="ij")

        # Laplacian in Fourier domain: -4 * pi^2 * (kx^2 + ky^2)
        k_sq = 4.0 * (math.pi ** 2) * (Kx ** 2 + Ky ** 2)
        # Avoid division by zero at DC frequency (k=0)
        k_sq[0, 0] = 1.0

        # Physical permittivity scaling
        eps = VACUUM_PERMITTIVITY * self.eps_r

        # FFT of charge density
        rho_fft = torch.fft.fft2(charge_density)

        # Potential in Fourier domain: Φ_fft = ρ_fft / (eps * k_sq)
        phi_fft = rho_fft / (eps * k_sq.unsqueeze(0).unsqueeze(0))
        phi_fft[:, :, 0, 0] = 0.0  # Zero DC offset

        # Inverse FFT to get real potential
        potential_phi = torch.fft.ifft2(phi_fft).real
        return potential_phi

    def compute_electric_field(self, potential_phi: torch.Tensor) -> torch.Tensor:
        """
        Computes electric field vector E = -∇Φ using central finite differences.
        Args:
            potential_phi: Tensor of shape (B, 1, H, W)
        Returns:
            electric_field: Tensor of shape (B, 2, H, W) [Ex, Ey] in V/m
        """
        dx = self.pixel_size_nm * 1e-9

        # Gradient along X (columns)
        grad_x = (torch.roll(potential_phi, shifts=-1, dims=-1) - torch.roll(potential_phi, shifts=1, dims=-1)) / (2.0 * dx)
        # Gradient along Y (rows)
        grad_y = (torch.roll(potential_phi, shifts=-1, dims=-2) - torch.roll(potential_phi, shifts=1, dims=-2)) / (2.0 * dx)

        e_x = -grad_x
        e_y = -grad_y
        return torch.cat([e_x, e_y], dim=1)

    def compute_deflection_field(self, charge_density: torch.Tensor, interaction_depth_nm: float = 20.0) -> torch.Tensor:
        """
        Computes 2D lateral pixel deflection vector field Δ(x, y) in pixel units.
        Δx = (e / (2 * m_e * v_z^2)) * Ex * L_eff
        Args:
            charge_density: Tensor of shape (B, 1, H, W)
            interaction_depth_nm: Effective vertical distance of electron travel near the surface.
        Returns:
            deflection_flow: Tensor of shape (B, 2, H, W) [Δx_norm, Δy_norm] normalized to [-1, 1] for grid_sample.
        """
        potential = self.solve_poisson_fft(charge_density)
        electric_field = self.compute_electric_field(potential)  # (B, 2, H, W)

        l_eff = interaction_depth_nm * 1e-9
        # Deflection in meters: d = 0.5 * a * t^2 = 0.5 * (e*E/m) * (L/v)^2
        t_flight = l_eff / max(self.electron_velocity, 1e4)
        deflection_meters = 0.5 * (ELECTRON_CHARGE / ELECTRON_MASS) * electric_field * (t_flight ** 2)

        # Convert deflection meters into normalized grid coordinates [-1, 1]
        dx_m = self.pixel_size_nm * 1e-9
        deflection_pixels_x = deflection_meters[:, 0:1, :, :] / dx_m
        deflection_pixels_y = deflection_meters[:, 1:2, :, :] / dx_m

        B, _, H, W = charge_density.shape
        norm_flow_x = (deflection_pixels_x / (W / 2.0))
        norm_flow_y = (deflection_pixels_y / (H / 2.0))

        return torch.cat([norm_flow_x, norm_flow_y], dim=1)
