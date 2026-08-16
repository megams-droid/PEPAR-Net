"""
PEPAR-Net: Energy-Aware Inversion Module (EAIM)
Compensates for Inelastic Kinetic Energy Dissipation & Shadowing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyAwareInversionModule(nn.Module):
    """
    Energy-Aware Inversion Module (EAIM):
    Models the kinetic energy loss caused by electron collisions with silicon nuclei in 3D trenches.
    Restores contrast attenuation and eliminates artificial shadowing/vignetting in high-aspect ratio topographies.
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32):
        super().__init__()
        # Inelastic scattering energy loss estimator
        self.energy_estimator = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=1),
            nn.Sigmoid()  # Estimated kinetic energy ratio [0.1, 1.0]
        )

        # Inelastic compensation gating
        self.compensation_gate = nn.Sequential(
            nn.Conv2d(in_channels + 1, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input degraded SEM tensor (B, 1, H, W)
        Returns:
            x_restored_energy: Energy-compensated tensor (B, 1, H, W)
            kinetic_energy_map: Estimated relative kinetic energy map (B, 1, H, W)
        """
        # Estimate remaining kinetic energy of secondary electrons (1.0 = full energy, 0.2 = deep trench loss)
        kinetic_energy_map = 0.2 + 0.8 * self.energy_estimator(x)

        # Inversion of inelastic energy dissipation: I_corrected = I_meas / (E_k^gamma)
        energy_weight = torch.pow(kinetic_energy_map, 0.6)
        x_boosted = x / torch.clamp(energy_weight, min=0.2)

        # Refined residual compensation
        concat_feat = torch.cat([x_boosted, kinetic_energy_map], dim=1)
        gate_res = self.compensation_gate(concat_feat)

        x_restored_energy = torch.clamp(x_boosted + 0.3 * gate_res, 0.0, 1.0)
        return x_restored_energy, kinetic_energy_map
