"""
PEPAR-Net: Master Multi-Physics Loss Architecture
Complete Mathematical Loss Formulation for Nanometer Electron Path Inversion
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from pepar_net.physics.lambert_scatter import LambertianScatteringModel


def ssim_loss_calc(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, c1: float = 0.01**2, c2: float = 0.03**2) -> torch.Tensor:
    """
    Differentiable Structural Similarity (SSIM) Loss calculation.
    """
    # Gaussian window creation
    sigma = 1.5
    gauss = torch.tensor(
        [math.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)],
        device=img1.device,
        dtype=img1.dtype
    )
    gauss = gauss / gauss.sum()
    _1D_window = gauss.unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(img1.size(1), 1, window_size, window_size).contiguous()

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=img1.size(1))
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=img2.size(1))

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=img1.size(1)) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=img2.size(1)) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=img1.size(1)) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return 1.0 - ssim_map.mean()


class MasterPhysicsLoss(nn.Module):
    """
    Master Loss Function:
    L_Total = (λ_1 * L_Charbonnier) + (λ_2 * L_Sobel) + (λ_3 * L_SSIM) +
              (λ_4 * L_FFT) + (λ_5 * L_LER) + (λ_6 * L_Scatter_Physics) + (λ_7 * L_Energy_Inversion)
    """

    def __init__(
        self,
        lambda_charbonnier: float = 1.0,
        lambda_sobel: float = 0.5,
        lambda_ssim: float = 0.3,
        lambda_fft: float = 0.2,
        lambda_ler: float = 0.4,
        lambda_scatter_physics: float = 0.35,
        lambda_energy_inversion: float = 0.25,
        charbonnier_eps: float = 1e-3,
    ):
        super().__init__()
        self.lambda_1 = lambda_charbonnier
        self.lambda_2 = lambda_sobel
        self.lambda_3 = lambda_ssim
        self.lambda_4 = lambda_fft
        self.lambda_5 = lambda_ler
        self.lambda_6 = lambda_scatter_physics
        self.lambda_7 = lambda_energy_inversion
        self.eps = charbonnier_eps

        self.lambert_model = LambertianScatteringModel()

        # Sobel convolution kernels for X and Y gradients
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def charbonnier_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        L_Charbonnier = sqrt((I_Restored - I_GT)^2 + eps^2)
        Suppresses Poisson-Gaussian speckle without edge over-smoothing.
        """
        diff = pred - target
        loss = torch.sqrt(diff * diff + (self.eps ** 2))
        return torch.mean(loss)

    def sobel_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        L_Sobel = ||Grad_X(I_Restored) - Grad_X(I_GT)||_1 + ||Grad_Y(I_Restored) - Grad_Y(I_GT)||_1
        """
        gx_pred = F.conv2d(pred, self.sobel_x, padding=1)
        gy_pred = F.conv2d(pred, self.sobel_y, padding=1)

        gx_target = F.conv2d(target, self.sobel_x, padding=1)
        gy_target = F.conv2d(target, self.sobel_y, padding=1)

        loss_x = F.l1_loss(gx_pred, gx_target)
        loss_y = F.l1_loss(gy_pred, gy_target)
        return loss_x + loss_y

    def ssim_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        L_SSIM = 1 - SSIM(I_Restored, I_GT)
        """
        return ssim_loss_calc(pred, target)

    def fft_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        L_FFT = ||FFT(I_Restored) - FFT(I_GT)||_1
        Frequency-domain loss recovering sub-pixel features trapped in 3D trenches.
        """
        fft_pred = torch.fft.rfft2(pred, norm="backward")
        fft_target = torch.fft.rfft2(target, norm="backward")

        amp_pred = torch.abs(fft_pred)
        amp_target = torch.abs(fft_target)

        phase_pred = torch.angle(fft_pred)
        phase_target = torch.angle(fft_target)

        loss_amp = F.l1_loss(amp_pred, amp_target)
        loss_phase = F.l1_loss(phase_pred, phase_target)
        return loss_amp + 0.5 * loss_phase

    def ler_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        L_LER = ||Critical_Dimension(I_Restored) - Critical_Dimension(I_GT)||_1
        Computes 1D row-wise / column-wise critical dimension boundary widths
        to ensure Line Edge Roughness (LER) is preserved rather than smoothed away.
        """
        # Horizontal and vertical projected intensity profiles representing CD width
        cd_profile_x_pred = torch.mean(pred, dim=-2)  # (B, 1, W)
        cd_profile_x_target = torch.mean(target, dim=-2)

        cd_profile_y_pred = torch.mean(pred, dim=-1)  # (B, 1, H)
        cd_profile_y_target = torch.mean(target, dim=-1)

        loss_cd_x = F.l1_loss(cd_profile_x_pred, cd_profile_x_target)
        loss_cd_y = F.l1_loss(cd_profile_y_pred, cd_profile_y_target)
        return loss_cd_x + loss_cd_y

    def scatter_physics_loss(self, pred: torch.Tensor, sem_input: torch.Tensor) -> torch.Tensor:
        """
        L_Scatter_Physics = ||I_Restored - Scatter_Inversion_Function(I_SEM_Input, Angle_Lambert)||_2
        Enforces that restored structures obey forward Lambertian emission laws.
        """
        simulated_scatter = self.lambert_model.forward_scatter_simulation(pred)
        # Forward consistency: degraded input should correlate with forward simulated scatter
        loss = F.mse_loss(simulated_scatter, sem_input)
        return loss

    def energy_inversion_loss(self, est_kinetic_map: torch.Tensor, target_gt: torch.Tensor) -> torch.Tensor:
        """
        L_Energy_Inversion = ||Kinetic_Energy_Map(I_Restored) - Kinetic_Energy_Map(I_GT)||_1
        Compensates for contrast reduction caused by inelastic energy dissipation.
        """
        # Ground truth kinetic map: top surface has full energy (1.0), trenches have attenuated energy
        gt_height = target_gt * 45.0
        gt_kinetic_expected = self.lambert_model.compute_trench_escape_probability(gt_height)
        loss = F.l1_loss(est_kinetic_map, gt_kinetic_expected)
        return loss

    def forward(self, outputs: dict, target_gt: torch.Tensor, sem_input: torch.Tensor) -> dict:
        """
        Computes total master loss and individual loss components.
        """
        restored = outputs["restored"]
        est_kinetic_map = outputs.get("kinetic_energy_map", restored)

        l_charb = self.charbonnier_loss(restored, target_gt)
        l_sobel = self.sobel_loss(restored, target_gt)
        l_ssim = self.ssim_loss(restored, target_gt)
        l_fft = self.fft_loss(restored, target_gt)
        l_ler = self.ler_loss(restored, target_gt)
        l_scatter = self.scatter_physics_loss(restored, sem_input)
        l_energy = self.energy_inversion_loss(est_kinetic_map, target_gt)

        total_loss = (
            self.lambda_1 * l_charb +
            self.lambda_2 * l_sobel +
            self.lambda_3 * l_ssim +
            self.lambda_4 * l_fft +
            self.lambda_5 * l_ler +
            self.lambda_6 * l_scatter +
            self.lambda_7 * l_energy
        )

        return {
            "total_loss": total_loss,
            "charbonnier_loss": l_charb,
            "sobel_loss": l_sobel,
            "ssim_loss": l_ssim,
            "fft_loss": l_fft,
            "ler_loss": l_ler,
            "scatter_physics_loss": l_scatter,
            "energy_inversion_loss": l_energy,
        }
