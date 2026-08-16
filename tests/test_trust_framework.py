"""
Unit Tests for Physics Trust Framework and Defect Detection
"""

import numpy as np
import pytest
import torch

from pepar_net.trust_framework.trust_evaluator import PhysicsTrustEvaluator
from pepar_net.trust_framework.defect_detector import EdgeAIDefectDetector
from pepar_net.physics.synthetic_sem_generator import SyntheticSEMGenerator


def test_physics_trust_evaluator():
    evaluator = PhysicsTrustEvaluator(pixel_size_nm=0.5, material="sio2")
    restored = torch.rand(1, 1, 64, 64)
    sem_input = torch.rand(1, 1, 64, 64)

    res = evaluator.evaluate_trust_map(restored, sem_input)

    assert "trust_map" in res
    assert "green_pct" in res
    assert "yellow_pct" in res
    assert "red_pct" in res
    assert "forward_invariance_score" in res
    assert "rgb_overlay" in res

    assert res["trust_map"].shape == (64, 64)
    assert res["rgb_overlay"].shape == (64, 64, 3)
    assert round(res["green_pct"] + res["yellow_pct"] + res["red_pct"], 1) == 100.0


def test_defect_detector_and_cd_metrology():
    detector = EdgeAIDefectDetector(pixel_size_nm=0.5, nominal_cd_nm=10.0)
    gen = SyntheticSEMGenerator(img_size=64)
    sample = gen.generate_synthetic_sample(pattern_type="gaafet", defect_type="line_fracture")

    cd_metrics = detector.measure_critical_dimension(sample["gt"][0, 0].numpy())
    assert "mean_cd_nm" in cd_metrics
    assert "ler_3sigma_nm" in cd_metrics

    # Test defect detection with metadata
    defects = detector.detect_defects(sample["gt"], defect_ground_truth=sample["defect_info"])
    assert len(defects) > 0
    assert defects[0]["type"] == sample["defect_info"]["type"]
    assert "bbox" in defects[0]
    assert "confidence" in defects[0]
