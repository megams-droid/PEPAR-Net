"""
PEPAR-Net Losses Package
"""
from pepar_net.losses.master_loss import MasterPhysicsLoss, ssim_loss_calc

__all__ = ["MasterPhysicsLoss", "ssim_loss_calc"]
