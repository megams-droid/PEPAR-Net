"""
PEPAR-Net: Physics-Informed Electron Path Alignment and Restoration Network
A Pure Software-Based Real-Time Physics Inversion Engine for Next-Generation KLA Wafer Inspection
"""

__version__ = "1.0.0"
__author__ = "PEPAR-Net Research & Engineering Team"

from pepar_net.models.pepar_net_model import PEPARNet
from pepar_net.physics.maxwell_solver import MaxwellElectrostaticSolver
from pepar_net.physics.lambert_scatter import LambertianScatteringModel
from pepar_net.physics.synthetic_sem_generator import SyntheticSEMGenerator
from pepar_net.losses.master_loss import MasterPhysicsLoss
from pepar_net.trust_framework.trust_evaluator import PhysicsTrustEvaluator
from pepar_net.trust_framework.defect_detector import EdgeAIDefectDetector
from pepar_net.benchmark.latency_benchmark import LatencyBenchmark

__all__ = [
    "PEPARNet",
    "MaxwellElectrostaticSolver",
    "LambertianScatteringModel",
    "SyntheticSEMGenerator",
    "MasterPhysicsLoss",
    "PhysicsTrustEvaluator",
    "EdgeAIDefectDetector",
    "LatencyBenchmark",
]
