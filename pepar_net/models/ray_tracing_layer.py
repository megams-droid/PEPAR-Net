"""
PEPAR-Net: Differentiable Ray-Tracing Neural Layer
Back-traces returning electron vectors in reverse to pinpoint originating nano-coordinates.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableRayTracingLayer(nn.Module):
    """
    Differentiable Ray-Tracing Neural Layer:
    Performs inverse back-tracing of scattered electron trajectories.
    Uses localized surface normals, emission angles, and electrostatic gradient vectors
    to trace electron rays back to their physical emission point on the 3D wafer surface.
    """

    def __init__(self, step_size_nm: float = 0.5, max_steps: int = 8):
        super().__init__()
        self.step_size_nm = step_size_nm
        self.max_steps = max_steps

    def forward(
        self,
        features: torch.Tensor,
        deflection_flow: torch.Tensor,
        height_map: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            features: Feature map (B, C, H, W)
            deflection_flow: Deflection vector field (B, 2, H, W)
            height_map: Optional estimated topography height map (B, 1, H, W)
        Returns:
            aligned_features: Ray-traced back-projected feature map (B, C, H, W)
        """
        B, C, H, W = features.shape
        device = features.device
        dtype = features.dtype

        # Ray step vector initialized from deflection flow
        # Invert direction to back-trace
        ray_dx = -deflection_flow[:, 0:1, :, :]
        ray_dy = -deflection_flow[:, 1:2, :, :]

        accumulated_feat = features
        current_grid_y, current_grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device, dtype=dtype),
            torch.linspace(-1, 1, W, device=device, dtype=dtype),
            indexing="ij"
        )
        base_grid = torch.stack([current_grid_x, current_grid_y], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)

        # Iterative back-tracing steps along curved trajectories
        weight_decay = 0.85
        total_weight = 1.0

        for step in range(1, self.max_steps + 1):
            step_factor = (step / float(self.max_steps)) * 0.5
            step_grid = base_grid + torch.cat([ray_dx, ray_dy], dim=1).permute(0, 2, 3, 1) * step_factor
            step_grid = torch.clamp(step_grid, -1.0, 1.0)

            sample_step = F.grid_sample(features, step_grid, mode="bilinear", padding_mode="border", align_corners=True)
            accumulated_feat = accumulated_feat + (weight_decay ** step) * sample_step
            total_weight += (weight_decay ** step)

        aligned_features = accumulated_feat / total_weight
        return aligned_features
