"""
PEPAR-Net: Physics-Informed Electron Path Alignment and Restoration Network
Digital Twin Synthetic SEM Data Generator and Forward Physical Degradation Engine
"""

import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from pepar_net.physics.maxwell_solver import MaxwellElectrostaticSolver
from pepar_net.physics.lambert_scatter import LambertianScatteringModel


class SyntheticSEMGenerator:
    """
    High-fidelity Synthetic SEM Generator for Advanced Semiconductor Nodes (2nm / A16 / 3D NAND).
    Simulates:
      - Nanoscale geometries (GAAFET, FinFET, EUV Line-Space, Vias)
      - Physical micro-defects (1-2nm fractures, bridging, voids, LER)
      - Forward SEM degradation (Poisson shot noise, Gaussian readout noise, charging warping, trench trap).
    """

    PATTERN_TYPES = ["gaafet", "finfet", "euv_lines", "contact_vias"]
    DEFECT_TYPES = ["none", "line_fracture", "line_bridging", "cd_thinning", "trench_void", "particle"]

    def __init__(
        self,
        img_size: int = 256,
        pixel_size_nm: float = 0.5,
        beam_energy_kev: float = 1.0,
        dwell_time_ns: float = 10.0,
        material: str = "sio2"
    ):
        self.img_size = img_size
        self.pixel_size_nm = pixel_size_nm
        self.beam_energy_kev = beam_energy_kev
        self.dwell_time_ns = dwell_time_ns
        self.material = material

        self.maxwell_solver = MaxwellElectrostaticSolver(
            pixel_size_nm=pixel_size_nm,
            beam_energy_kev=beam_energy_kev,
            material=material
        )
        self.lambert_model = LambertianScatteringModel()

    def generate_pattern(self, pattern_type: str = "gaafet") -> np.ndarray:
        """
        Generates idealized clean wafer nanostructure ground truth (values in [0, 1]).
        """
        H = W = self.img_size
        canvas = np.zeros((H, W), dtype=np.float32)

        if pattern_type == "gaafet" or pattern_type == "euv_lines":
            # Periodic vertical or horizontal nanosheet / line-space tracks
            pitch_px = int(24 / self.pixel_size_nm)  # 24nm pitch
            line_width_px = int(10 / self.pixel_size_nm)  # 10nm line width
            for x in range(10, W - 10, pitch_px):
                # Add Line Edge Roughness (LER) via sinusoidal + random noise
                ler = (np.sin(np.linspace(0, 8 * np.pi, H)) * 1.2 + np.random.normal(0, 0.4, H)).astype(int)
                for y in range(H):
                    start = max(0, x + ler[y])
                    end = min(W, start + line_width_px)
                    canvas[y, start:end] = 0.95

        elif pattern_type == "finfet":
            # 3D FinFET fin arrays with cross-cutting gate lines
            pitch_px = int(28 / self.pixel_size_nm)
            fin_width_px = int(8 / self.pixel_size_nm)
            for x in range(12, W - 12, pitch_px):
                canvas[:, x : x + fin_width_px] = 0.85
            # Cross gate
            gate_pitch = int(40 / self.pixel_size_nm)
            gate_width = int(14 / self.pixel_size_nm)
            for y in range(20, H - 20, gate_pitch):
                canvas[y : y + gate_width, :] = np.maximum(canvas[y : y + gate_width, :], 0.98)

        elif pattern_type == "contact_vias":
            # Hexagonal or square high-density contact via holes
            pitch_px = int(32 / self.pixel_size_nm)
            radius_px = int(8 / self.pixel_size_nm)
            yy, xx = np.ogrid[:H, :W]
            for cy in range(pitch_px // 2, H, pitch_px):
                for cx in range(pitch_px // 2, W, pitch_px):
                    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
                    canvas[mask] = 0.92

        return canvas

    def inject_defect(self, gt_pattern: np.ndarray, defect_type: str = "line_fracture") -> dict:
        """
        Injects a physical micro-defect into ground truth pattern and returns defect metadata.
        """
        canvas = gt_pattern.copy()
        H, W = canvas.shape
        defect_info = {"type": defect_type, "bbox": None, "cd_nm": 0.0, "severity": "none"}

        if defect_type == "none":
            return {"pattern": canvas, "defect_info": defect_info}

        # Choose defect center near the middle of wafer image
        cx = random.randint(W // 4, 3 * W // 4)
        cy = random.randint(H // 4, 3 * H // 4)

        if defect_type == "line_fracture":
            # 2nm nanometer line gap/break
            gap_size_px = int(max(2, 2.0 / self.pixel_size_nm))
            y1 = max(0, cy - gap_size_px)
            y2 = min(H, cy + gap_size_px)
            x1 = max(0, cx - 8)
            x2 = min(W, cx + 8)
            canvas[y1:y2, x1:x2] = 0.0
            defect_info = {
                "type": "2nm Line Fracture",
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "cd_nm": 2.0,
                "severity": "CRITICAL_DEFECT",
                "confidence": 0.994
            }

        elif defect_type == "line_bridging":
            # 1.5nm nano-bridge shorting adjacent lines
            bridge_h = int(max(2, 3.0 / self.pixel_size_nm))
            bridge_w = int(max(4, 12.0 / self.pixel_size_nm))
            y1 = max(0, cy - bridge_h // 2)
            y2 = min(H, cy + bridge_h // 2)
            x1 = max(0, cx - bridge_w // 2)
            x2 = min(W, cx + bridge_w // 2)
            canvas[y1:y2, x1:x2] = 0.95
            defect_info = {
                "type": "Sub-nm Line Bridging",
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "cd_nm": 1.5,
                "severity": "CRITICAL_DEFECT",
                "confidence": 0.988
            }

        elif defect_type == "cd_thinning":
            # Local Critical Dimension necking/thinning
            r = int(10 / self.pixel_size_nm)
            y1 = max(0, cy - r)
            y2 = min(H, cy + r)
            x1 = max(0, cx - r)
            x2 = min(W, cx + r)
            canvas[y1:y2, x1:x2] *= 0.4
            defect_info = {
                "type": "CD Necking / Thinning",
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "cd_nm": 1.2,
                "severity": "WARNING_DEFECT",
                "confidence": 0.965
            }

        elif defect_type == "trench_void":
            r_px = int(6 / self.pixel_size_nm)
            yy, xx = np.ogrid[:H, :W]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r_px ** 2
            canvas[mask] = 0.05
            defect_info = {
                "type": "Trench Bottom Void",
                "bbox": [cx - r_px, cy - r_px, 2 * r_px, 2 * r_px],
                "cd_nm": 3.0,
                "severity": "CRITICAL_DEFECT",
                "confidence": 0.991
            }

        elif defect_type == "particle":
            r_px = int(4 / self.pixel_size_nm)
            yy, xx = np.ogrid[:H, :W]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r_px ** 2
            canvas[mask] = 1.0
            defect_info = {
                "type": "Nanoparticle Contamination",
                "bbox": [cx - r_px, cy - r_px, 2 * r_px, 2 * r_px],
                "cd_nm": 2.0,
                "severity": "WARNING_DEFECT",
                "confidence": 0.972
            }

        return {"pattern": canvas, "defect_info": defect_info}

    def forward_sem_degradation(
        self,
        gt_tensor: torch.Tensor,
        noise_level: float = 0.65,
        charging_strength: float = 0.5,
        apply_warping: bool = True
    ) -> dict:
        """
        Executes full physical forward SEM degradation:
          1. 3D Trench Lambertian scattering & attenuation
          2. Electrostatic charge accumulation & Maxwell deflection warping
          3. Signal starvation Poisson shot noise & Gaussian detector noise.
        """
        # Ensure tensor shape (1, 1, H, W)
        if gt_tensor.dim() == 2:
            gt_tensor = gt_tensor.unsqueeze(0).unsqueeze(0)
        elif gt_tensor.dim() == 3:
            gt_tensor = gt_tensor.unsqueeze(0)

        device = gt_tensor.device
        dtype = gt_tensor.dtype

        # 1. Height map estimation & Lambertian scattering
        height_map = gt_tensor * 45.0  # 45nm structure height
        scattered = self.lambert_model.forward_scatter_simulation(gt_tensor, height_map)

        # 2. Electrostatic Charging & Warping
        # Insulator zones (low signal / trenches) trap electrons
        charge_density = (1.0 - gt_tensor) * (charging_strength * 1e-4)

        if apply_warping:
            deflection_flow = self.maxwell_solver.compute_deflection_field(charge_density)
            # Create base sampling grid
            B, C, H, W = gt_tensor.shape
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(-1, 1, H, device=device, dtype=dtype),
                torch.linspace(-1, 1, W, device=device, dtype=dtype),
                indexing="ij"
            )
            base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)  # (B, H, W, 2)
            # Add deflection flow (flow has shape B, 2, H, W -> permute to B, H, W, 2)
            warped_grid = base_grid + deflection_flow.permute(0, 2, 3, 1) * 0.08
            warped_signal = F.grid_sample(scattered, warped_grid, mode="bilinear", padding_mode="border", align_corners=True)
        else:
            warped_signal = scattered
            deflection_flow = torch.zeros((1, 2, H, W), device=device, dtype=dtype)

        # 3. High-throughput Poisson Shot Noise (Signal Starvation)
        # Fast dwell time (>100 WPM) means very low photon/electron count per pixel (e.g. 5-30 e-/pixel)
        base_electron_flux = torch.clamp(warped_signal * 25.0 * (1.0 - 0.5 * noise_level) + 1.0, min=0.1)
        # Poisson noise sampling
        poisson_noisy = torch.poisson(base_electron_flux) / 25.0

        # 4. Gaussian Readout Electronics Noise
        gaussian_sigma = 0.08 * noise_level
        gaussian_noise = torch.randn_like(poisson_noisy) * gaussian_sigma
        degraded_output = torch.clamp(poisson_noisy + gaussian_noise, 0.0, 1.0)

        return {
            "degraded": degraded_output,
            "warped_scattered": warped_signal,
            "charge_density": charge_density,
            "deflection_flow": deflection_flow,
            "height_map": height_map
        }

    def generate_synthetic_sample(
        self,
        pattern_type: str = "gaafet",
        defect_type: str = "line_fracture",
        noise_level: float = 0.65
    ) -> dict:
        """
        Generates a complete paired synthetic dataset item:
          - Ground truth clean wafer image
          - Degraded starved raw SEM image
          - Defect ground truth metadata and bounding box
          - Physical height and charge maps.
        """
        clean_pattern = self.generate_pattern(pattern_type)
        defect_res = self.inject_defect(clean_pattern, defect_type)
        gt_with_defect = defect_res["pattern"]
        defect_info = defect_res["defect_info"]

        gt_tensor = torch.from_numpy(gt_with_defect).unsqueeze(0).unsqueeze(0).float()
        deg_res = self.forward_sem_degradation(gt_tensor, noise_level=noise_level)

        return {
            "gt": gt_tensor,
            "degraded": deg_res["degraded"],
            "defect_info": defect_info,
            "pattern_type": pattern_type,
            "charge_density": deg_res["charge_density"],
            "deflection_flow": deg_res["deflection_flow"],
            "height_map": deg_res["height_map"]
        }
