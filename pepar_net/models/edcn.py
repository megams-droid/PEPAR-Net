"""
PEPAR-Net: Electrostatic Deflection Correction Network (EDCN)
Calculates Localized Charging and Performs Real-Time Geometric Un-Warping
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pepar_net.physics.maxwell_solver import MaxwellElectrostaticSolver


class ElectrostaticDeflectionCorrectionNetwork(nn.Module):
    """
    Electrostatic Deflection Correction Network (EDCN):
    Computes localized charge accumulation from insulating oxides/dielectrics,
    predicts Maxwell deflection vector fields, and executes real-time geometric un-warping
    to project shifted electron signals back to their exact originating nano-coordinates ("Virtual Beam Alignment").
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32, pixel_size_nm: float = 0.5):
        super().__init__()
        self.pixel_size_nm = pixel_size_nm
        self.maxwell_solver = MaxwellElectrostaticSolver(pixel_size_nm=pixel_size_nm)

        # Neural charge distribution density estimator
        self.charge_estimator = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=1),
            nn.Sigmoid()  # Normalized charge accumulation [0, 1]
        )

        # Refinement flow predictor (learns residual non-linear fringe field components)
        self.flow_refiner = nn.Sequential(
            nn.Conv2d(in_channels + 2, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 2, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input feature/image tensor (B, 1, H, W)
        Returns:
            x_unwarped: Realignment/un-warped tensor (B, 1, H, W)
            charge_density: Estimated charge density map (B, 1, H, W)
            inverse_flow: Inverse deflection flow field (B, 2, H, W)
        """
        B, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        # 1. Estimate localized surface charge density
        charge_density = self.charge_estimator(x)

        # 2. Compute physics-based electrostatic deflection flow via Maxwell solver
        physics_flow = self.maxwell_solver.compute_deflection_field(charge_density * 1e-4)

        # 3. Predict neural residual flow refinement
        flow_input = torch.cat([x, physics_flow], dim=1)
        residual_flow = self.flow_refiner(flow_input) * 0.05  # subtle micro-deflection tuning

        # Combined inverse deflection flow (reversing path deflection)
        inverse_flow = -(physics_flow + residual_flow)

        # 4. Construct normalized spatial sampling grid for un-warping
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device, dtype=dtype),
            torch.linspace(-1, 1, W, device=device, dtype=dtype),
            indexing="ij"
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)  # (B, H, W, 2)

        # Apply inverse flow to construct re-aligned coordinate grid
        realigned_grid = base_grid + inverse_flow.permute(0, 2, 3, 1)
        realigned_grid = torch.clamp(realigned_grid, -1.0, 1.0)

        # Differentiable spatial resampler
        x_unwarped = F.grid_sample(x, realigned_grid, mode="bilinear", padding_mode="border", align_corners=True)

        return x_unwarped, charge_density, inverse_flow
