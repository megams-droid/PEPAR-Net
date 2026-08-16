"""
PEPAR-Net: Master Physics-Informed Electron Path Alignment and Restoration Network
A Pure Software-Based Real-Time Physics Inversion Engine for Next-Gen KLA SEM Inspection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pepar_net.models.eaim import EnergyAwareInversionModule
from pepar_net.models.edcn import ElectrostaticDeflectionCorrectionNetwork
from pepar_net.models.dse_frm import DepthSensitiveEdgeFeatureRecoveryModule
from pepar_net.models.ray_tracing_layer import DifferentiableRayTracingLayer


class PEPARNet(nn.Module):
    """
    PEPAR-Net Master Architecture:
    Integrates EAIM, EDCN, DSE-FRM, and Differentiable Ray-Tracing into a cohesive,
    sub-3ms real-time edge network for nanometer semiconductor defect restoration.
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32, pixel_size_nm: float = 0.5):
        super().__init__()
        self.pixel_size_nm = pixel_size_nm

        # 1. Front-end feature encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # 2. Physics-Informed Modules
        self.eaim = EnergyAwareInversionModule(in_channels=1, base_channels=base_channels)
        self.edcn = ElectrostaticDeflectionCorrectionNetwork(in_channels=1, base_channels=base_channels, pixel_size_nm=pixel_size_nm)
        self.ray_tracer = DifferentiableRayTracingLayer(step_size_nm=pixel_size_nm)
        self.dse_frm = DepthSensitiveEdgeFeatureRecoveryModule(in_channels=1, base_channels=base_channels)

        # 3. Residual Feature Extraction Backbone
        self.res_block1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
        )
        self.res_block2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
        )

        # 4. Reconstruction Heads
        # Primary Restored Image Head
        self.restoration_head = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        # 3D Wafer Tomography / Height Estimation Head
        self.height_head = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()  # Normalized height [0, 1] (multiplied by depth scale e.g. 50nm)
        )

        # Physics Trust & Uncertainty Map Head
        self.trust_head = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()  # Trust score [0, 1] (1 = 100% physics conforming, 0 = defect / severe anomaly)
        )

    def forward(self, sem_input: torch.Tensor) -> dict:
        """
        Args:
            sem_input: Raw degraded SEM image (B, 1, H, W)
        Returns:
            Dictionary containing:
              - restored: High-resolution physics-restored image (B, 1, H, W)
              - kinetic_energy_map: Estimated kinetic energy (B, 1, H, W)
              - charge_density: Estimated electrostatic charge density (B, 1, H, W)
              - inverse_flow: Electron path deflection correction flow (B, 2, H, W)
              - height_map: 3D wafer topography height map (B, 1, H, W)
              - trust_map: Physics confidence / defect indicator map (B, 1, H, W)
        """
        # Step 1: Inelastic Kinetic Energy Loss Compensation
        energy_restored, kinetic_energy_map = self.eaim(sem_input)

        # Step 2: Electrostatic Charging Estimation & Virtual Beam Alignment (Un-warping)
        unwarped_signal, charge_density, inverse_flow = self.edcn(energy_restored)

        # Step 3: Depth-Sensitive High-Frequency 3D Trench Recovery
        freq_recovered = self.dse_frm(unwarped_signal)

        # Step 4: Multi-scale Feature Encoding & Ray Tracing
        feat_enc = self.encoder(freq_recovered)
        feat_aligned = self.ray_tracer(feat_enc, inverse_flow)

        # Step 5: Feature Fusion & Residual Processing
        fused = torch.cat([feat_enc, feat_aligned], dim=1)
        res1 = F.leaky_relu(fused + self.res_block1(fused), 0.1)
        res2 = F.leaky_relu(res1 + self.res_block2(res1), 0.1)

        # Step 6: Multi-Task Reconstruction
        restored_img = self.restoration_head(res2)
        height_map = self.height_head(res2) * 50.0  # 0-50nm structure height
        trust_score = self.trust_head(res2)

        return {
            "restored": restored_img,
            "kinetic_energy_map": kinetic_energy_map,
            "charge_density": charge_density,
            "inverse_flow": inverse_flow,
            "height_map": height_map,
            "trust_map": trust_score,
            "unwarped_intermediate": unwarped_signal
        }
