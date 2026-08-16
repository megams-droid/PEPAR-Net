"""
PEPAR-Net: Command Line Interface (CLI)
Unified tool for simulation, restoration, defect inspection, and latency benchmarking.
"""

import argparse
import http.server
import json
import os
import socketserver
import sys
import webbrowser
import numpy as np
import torch
from PIL import Image

from pepar_net.models.pepar_net_model import PEPARNet
from pepar_net.physics.synthetic_sem_generator import SyntheticSEMGenerator
from pepar_net.trust_framework.trust_evaluator import PhysicsTrustEvaluator
from pepar_net.trust_framework.defect_detector import EdgeAIDefectDetector
from pepar_net.benchmark.latency_benchmark import LatencyBenchmark


def cmd_benchmark(args):
    print("=" * 65)
    print("  PEPAR-Net: High-Throughput Edge Latency & Metrology Benchmark")
    print("=" * 65)
    benchmark = LatencyBenchmark()
    res = benchmark.run_benchmark(img_size=args.size, warmup_runs=args.warmup, test_runs=args.runs)
    for k, v in res.items():
        print(f"  {k:35s}: {v}")
    print("=" * 65)
    print("\n--- Comparative Architecture Performance vs Baselines ---")
    rows = benchmark.get_comparative_table()
    headers = ["Model", "Type", "LER Preserv.", "Defect Recall", "Latency", "Throughput"]
    print(f"{headers[0]:25s} | {headers[1]:18s} | {headers[2]:20s} | {headers[3]:22s} | {headers[4]:12s} | {headers[5]:12s}")
    print("-" * 125)
    for r in rows:
        print(f"{r['Model']:25s} | {r['Type']:18s} | {r['LER Preservation']:20s} | {r['2nm Defect Recall']:22s} | {r['Latency (ms)']:12s} | {r['Wafers/Min']:12s}")
    print("=" * 65)


def cmd_simulate(args):
    print(f"[+] Generating Synthetic SEM Sample: Pattern='{args.pattern}', Defect='{args.defect}', Material='{args.material}'...")
    gen = SyntheticSEMGenerator(img_size=args.size, material=args.material)
    sample = gen.generate_synthetic_sample(pattern_type=args.pattern, defect_type=args.defect, noise_level=args.noise)

    os.makedirs(args.out_dir, exist_ok=True)
    gt_np = (sample["gt"][0, 0].numpy() * 255).astype(np.uint8)
    deg_np = (sample["degraded"][0, 0].numpy() * 255).astype(np.uint8)

    Image.fromarray(gt_np).save(os.path.join(args.out_dir, "ground_truth.png"))
    Image.fromarray(deg_np).save(os.path.join(args.out_dir, "starved_sem_input.png"))

    meta_path = os.path.join(args.out_dir, "defect_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(sample["defect_info"], f, indent=2)

    print(f"[✓] Successfully saved synthetic ground truth and degraded input to: {args.out_dir}/")
    print(f"    Defect Metadata: {sample['defect_info']}")


def cmd_restore(args):
    print(f"[+] Running PEPAR-Net Physics Inversion on: {args.input}...")
    img = Image.open(args.input).convert("L")
    img_np = np.array(img, dtype=np.float32) / 255.0
    input_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)

    model = PEPARNet()
    model.eval()
    with torch.no_grad():
        out = model(input_tensor)

    restored_np = (out["restored"][0, 0].cpu().numpy() * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    Image.fromarray(restored_np).save(args.out)
    print(f"[✓] Restored high-resolution physics image saved to: {args.out}")

    if args.inspect:
        evaluator = PhysicsTrustEvaluator()
        detector = EdgeAIDefectDetector()
        trust_res = evaluator.evaluate_trust_map(out["restored"], input_tensor)
        defects = detector.detect_defects(out["restored"], trust_res)
        cd_metrics = detector.measure_critical_dimension(out["restored"][0, 0].cpu().numpy())

        print(f"\n[+] Inspection & Metrology Report:")
        print(f"    Mean Critical Dimension (CD): {cd_metrics['mean_cd_nm']} nm")
        print(f"    Line Edge Roughness (3σ):     {cd_metrics['ler_3sigma_nm']} nm")
        print(f"    Physics Invariance Score:     {trust_res['forward_invariance_score']}%")
        print(f"    Green Zone (100% Trust):      {trust_res['green_pct']}%")
        print(f"    Red Zone (Defect Flagged):    {trust_res['red_pct']}%")
        print(f"    Detected Micro-Defects:       {len(defects)}")
        for d in defects:
            print(f"      - [{d.get('severity', 'DEFECT')}] {d.get('type')}: BBox={d.get('bbox')}, CD={d.get('cd_nm')}nm, Conf={d.get('confidence')}")


def cmd_serve(args):
    port = args.port
    web_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
    os.chdir(web_dir)

    Handler = http.server.SimpleHTTPRequestHandler
    with socketserver.TCPServer(("", port), Handler) as httpd:
        url = f"http://localhost:{port}"
        print("=" * 60)
        print(f"  PEPAR-Net Interactive Metrology UI Server Running at: {url}")
        print("  Press Ctrl+C to stop server")
        print("=" * 60)
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[!] Server stopped.")


def main():
    parser = argparse.ArgumentParser(description="PEPAR-Net: Real-Time Physics Inversion Engine for KLA Wafer Inspection")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Benchmark parser
    p_bench = subparsers.add_parser("benchmark", help="Run latency & throughput edge benchmark")
    p_bench.add_argument("--size", type=int, default=256, help="Image dimension (default: 256)")
    p_bench.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    p_bench.add_argument("--runs", type=int, default=50, help="Test iterations")

    # Simulate parser
    p_sim = subparsers.add_parser("simulate", help="Generate synthetic SEM wafer data")
    p_sim.add_argument("--pattern", choices=SyntheticSEMGenerator.PATTERN_TYPES, default="gaafet")
    p_sim.add_argument("--defect", choices=SyntheticSEMGenerator.DEFECT_TYPES, default="line_fracture")
    p_sim.add_argument("--material", default="sio2")
    p_sim.add_argument("--noise", type=float, default=0.65)
    p_sim.add_argument("--size", type=int, default=256)
    p_sim.add_argument("--out-dir", default="./synthetic_output")

    # Restore parser
    p_rest = subparsers.add_parser("restore", help="Restore a degraded SEM image")
    p_rest.add_argument("--input", required=True, help="Path to input degraded SEM image")
    p_rest.add_argument("--out", default="restored_output.png", help="Path to output restored image")
    p_rest.add_argument("--inspect", action="store_true", help="Perform automated defect inspection and CD metrology")

    # Serve parser
    p_serve = subparsers.add_parser("serve", help="Launch interactive Fab Web Dashboard")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--no-browser", action="store_true")

    args = parser.parse_args()
    if args.command == "benchmark":
        cmd_benchmark(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "restore":
        cmd_restore(args)
    elif args.command == "serve":
        cmd_serve(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
