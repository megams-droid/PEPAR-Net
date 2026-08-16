"""
PEPAR-Net: Depth-Sensitive Edge Feature Recovery Module (DSE-FRM)
Recovers High-Aspect-Ratio 3D Trench Signals via Frequency-Domain (FFT) Transformations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthSensitiveEdgeFeatureRecoveryModule(nn.Module):
    """
    Depth-Sensitive Edge Feature Recovery Module (DSE-FRM):
    Utilizes 2D Fast Fourier Transform (FFT) spectral decomposition to extract
    high-frequency sub-pixel edge signals trapped inside deep 3D vias and trenches.
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32):
        super().__init__()
        # Spatial branch for local edge preservation
        self.spatial_edge_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # Spectral branch operating on FFT amplitude & phase
        self.freq_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, base_channels, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, in_channels * 2, kernel_size=1),
        )

        # Fusion layer combining spatial edge features with spectral high-frequency details
        self.fusion = nn.Sequential(
            nn.Conv2d(base_channels + in_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature tensor (B, 1, H, W)
        Returns:
            x_recovered: Enhanced edge & deep-trench recovered tensor (B, 1, H, W)
        """
        B, C, H, W = x.shape

        # 1. Spatial edge extraction
        feat_spatial = self.spatial_edge_conv(x)

        # 2. Spectral 2D Fast Fourier Transform
        # RFFT2 transforms real spatial signals to complex frequency representation
        x_fft = torch.fft.rfft2(x, norm="backward")  # Shape: (B, C, H, W // 2 + 1)
        amp = torch.abs(x_fft)
        phase = torch.angle(x_fft)

        # Process spectral amplitude and phase
        freq_feat = torch.cat([amp, phase], dim=1)
        freq_processed = self.freq_conv(freq_feat)

        amp_new = F.relu(amp + freq_processed[:, :C, :, :])
        phase_new = phase + freq_processed[:, C:, :, :]

        # Reconstruct complex tensor from processed amplitude and phase
        x_fft_reconstructed = torch.polar(amp_new, phase_new)
        # Inverse RFFT back to spatial domain
        x_spectral_spatial = torch.fft.irfft2(x_fft_reconstructed, s=(H, W), norm="backward")

        # 3. Fusion of spatial edge features and spectral recovered detail
        fused_input = torch.cat([feat_spatial, x_spectral_spatial], dim=1)
        edge_detail = self.fusion(fused_input)

        x_recovered = x + edge_detail
        return x_recovered
