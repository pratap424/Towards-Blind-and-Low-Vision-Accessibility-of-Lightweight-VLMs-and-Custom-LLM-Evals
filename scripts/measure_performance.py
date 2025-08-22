#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

# Minimal inference harness: import the same helper used by the models
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from utils.smolvlmPAD import load_smolvlm_model  # type: ignore


def bytes_to_mb(num_bytes: int) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def measure_peak_ram_mb() -> float:
    process = psutil.Process(os.getpid())
    info = process.memory_info()
    return bytes_to_mb(info.rss)


def run_single_prompt(pipe, prompt: str, image_tensor=None, device: str = "cpu") -> str:
    # Generic generate call compatible with transformers pipelines and HF generate
    if hasattr(pipe, "__call__"):
        return pipe(prompt)
    if hasattr(pipe, "generate"):
        inputs = pipe.tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = pipe.model.generate(**inputs, max_new_tokens=64)
        return pipe.tokenizer.decode(outputs[0], skip_special_tokens=True)
    raise RuntimeError("Unknown pipeline interface for generation")


def main():
    parser = argparse.ArgumentParser(description="Measure latency, peak RAM, and report model size.")
    parser.add_argument("--model", required=True, choices=[
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "HuggingFaceTB/SmolVLM2-2.2B-Video-Instruct",
    ])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "int8"], help="Precision mode.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device for inference.")
    parser.add_argument("--prompt", default="Describe the scene in detail for a blind user.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs before measuring.")
    parser.add_argument("--runs", type=int, default=3, help="Measured runs.")
    parser.add_argument("--output", type=str, default="data/results/perf_summary.json")
    args = parser.parse_args()

    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"

    # Load model using helper (this wrapper should set dtype and quantization as needed)
    t0 = time.perf_counter()
    pipe = load_smolvlm_model(model_name=args.model, device=device, precision=args.precision)
    load_time_s = time.perf_counter() - t0

    # Estimate model size from disk cache if available
    # Fallback: report parameter size when possible
    model_size_mb = None
    try:
        if hasattr(pipe, "model"):
            num_params = sum(p.numel() for p in pipe.model.parameters())
            model_size_mb = round(num_params * 4 / (1024 * 1024), 2)  # fp32 rough
    except Exception:
        pass

    # Warmup
    for _ in range(args.warmup):
        _ = run_single_prompt(pipe, args.prompt, device=device)

    latencies_ms = []
    peak_rams_mb = []
    for _ in range(args.runs):
        ram_before = measure_peak_ram_mb()
        t_start = time.perf_counter()
        _ = run_single_prompt(pipe, args.prompt, device=device)
        gen_time_s = time.perf_counter() - t_start
        ram_after = measure_peak_ram_mb()
        latencies_ms.append(int(gen_time_s * 1000))
        peak_rams_mb.append(max(ram_before, ram_after))

    result = {
        "model": args.model,
        "precision": args.precision,
        "device": device,
        "load_time_s": round(load_time_s, 3),
        "latency_ms": {
            "runs": latencies_ms,
            "avg": round(sum(latencies_ms) / len(latencies_ms), 2),
        },
        "peak_ram_mb": {
            "runs": [round(x, 2) for x in peak_rams_mb],
            "max": round(max(peak_rams_mb), 2),
        },
        "approx_model_size_mb": model_size_mb,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main() 