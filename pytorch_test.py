#!/usr/bin/env python3
"""
pytorch_test.py
Simple PyTorch CUDA test script

Features:
- Prints PyTorch/CUDA environment
- Tests CPU vs GPU operations for correctness and timing
- Runs a single forward/backward training step on a small model
- Tests device-to-device copy if multiple GPUs available

Usage:
    python pytorch_test.py --brief   # short output
    python pytorch_test.py           # full tests

"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Tuple


def print_header(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def device_info() -> None:
    try:
        import torch
    except Exception:
        print("PyTorch is not installed. Install it to run CUDA tests.")
        print("See https://pytorch.org/get-started/locally/")
        sys.exit(1)

    print_header("Environment")
    print(f"PyTorch: {torch.__version__}")
    try:
        cuda_visible = torch.cuda.is_available()
    except Exception:
        cuda_visible = False
    print(f"CUDA available: {cuda_visible}")
    if cuda_visible:
        print(f"CUDA version (driver): {torch.version.cuda}")
        n = torch.cuda.device_count()
        print(f"CUDA devices: {n}")
        for i in range(n):
            name = torch.cuda.get_device_name(i)
            cap = torch.cuda.get_device_capability(i)
            print(f"  {i}: {name} (capability {cap[0]}.{cap[1]})")
            print(f"     current device: {torch.cuda.current_device()}")
    else:
        print("No CUDA devices found or PyTorch not built with CUDA support.")


def time_op(op, warmups=3, runs=10) -> Tuple[float, float]:
    """Returns (mean_ms, std_ms) for the op function (callable that executes the operation)."""
    import numpy as _np
    times = []
    # Warmups
    for _ in range(warmups):
        op()
    for _ in range(runs):
        t0 = time.perf_counter()
        op()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    import statistics
    return statistics.mean(times), statistics.stdev(times) if len(times) > 1 else 0.0


def cpu_gpu_matmul_test(device: str = "cuda", size: int = 1024, runs: int = 5, brief: bool = False):
    import torch

    print_header("Matrix multiply correctness & timing")
    print(f"Matrix size: {size}x{size}")
    a_cpu = torch.randn(size, size, dtype=torch.float32)
    b_cpu = torch.randn(size, size, dtype=torch.float32)

    # CPU reference
    print("Computing CPU matmul...")
    t0 = time.perf_counter()
    c_cpu = a_cpu @ b_cpu
    t1 = time.perf_counter()
    cpu_ms = (t1 - t0) * 1000.0
    print(f"CPU time: {cpu_ms:.2f} ms")

    if not torch.cuda.is_available():
        print("CUDA not available, skipping GPU tests.")
        return

    dev = torch.device(device)
    a_gpu = a_cpu.to(dev)
    b_gpu = b_cpu.to(dev)

    def matmul_op():
        torch.cuda.synchronize()
        _ = a_gpu @ b_gpu
        torch.cuda.synchronize()

    mean_ms, std_ms = time_op(matmul_op, warmups=2, runs=runs)
    print(f"GPU matmul mean: {mean_ms:.2f} ms  (std: {std_ms:.2f} ms) on device {device}")

    # Check correctness (compare results)
    c_gpu = (a_gpu @ b_gpu).to("cpu")
    try:
        max_err = (c_cpu - c_gpu).abs().max().item()
    except Exception:
        max_err = float('nan')
    print(f"Max abs error CPU vs GPU: {max_err:e}")
    if max_err < 1e-4:
        print("Result check: OK")
    else:
        print("Result check: WARNING — results differ more than expected")


def small_model_train_step(device: str = "cuda", batch_size: int = 64, brief: bool = False):
    import torch
    import torch.nn as nn
    import torch.optim as optim

    print_header("Small model forward/backward test")
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 10))
    model.to(dev)
    optim_ = optim.SGD(model.parameters(), lr=1e-2)

    x = torch.randn(batch_size, 1024, device=dev)
    target = torch.empty(batch_size, dtype=torch.long, device=dev).random_(0, 10)

    def train_step():
        optim_.zero_grad()
        out = model(x)
        loss = nn.functional.cross_entropy(out, target)
        loss.backward()
        optim_.step()
        return loss.item()

    # Single step
    print("Running single train step to validate forward & backward...")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    loss_val = train_step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    ms = (t1 - t0) * 1000.0
    print(f"One train step: loss={loss_val:.4f} — time: {ms:.2f} ms on {dev}")


def multi_gpu_test():
    import torch
    if not torch.cuda.is_available():
        print("CUDA not available — skipping multi-GPU tests.")
        return
    n = torch.cuda.device_count()
    if n < 2:
        print("Only one GPU detected — skipping multi-GPU device-to-device transfers.")
        return
    print_header("Multi-GPU device-to-device test")
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    print("Allocating tensor on GPU 0 and copying to GPU 1 and back...")
    a0 = torch.randn(1024, 1024, device=dev0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    a1 = a0.to(dev1)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    copy_ms = (t1 - t0) * 1000.0
    # copy back
    t2 = time.perf_counter()
    b0 = a1.to(dev0)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    copy_back_ms = (t3 - t2) * 1000.0
    print(f"Device0->Device1 copy time: {copy_ms:.2f} ms; back: {copy_back_ms:.2f} ms")
    # Quick data check
    diff_max = (a0 - b0).abs().max().item()
    print(f"Max abs diff after roundtrip: {diff_max:e}")


def main():
    parser = argparse.ArgumentParser(description="PyTorch CUDA test script")
    parser.add_argument("--size", type=int, default=1024, help="matrix size (N x N)")
    parser.add_argument("--device", type=str, default="cuda", help="device to test: cuda or cuda:0, cuda:1, cpu")
    parser.add_argument("--batch", type=int, default=64, help="batch size for small model training step")
    parser.add_argument("--runs", type=int, default=5, help="number of matmul runs for timing")
    parser.add_argument("--brief", action="store_true", help="brief output (fewer prints)")
    args = parser.parse_args()

    device_info()
    if args.brief:
        print_header("Quick GPU check (brief)")
        try:
            import torch
            if torch.cuda.is_available():
                dev = torch.device(args.device if args.device.startswith("cuda") else "cuda")
                a = torch.randn(64, 64, device=dev)
                b = torch.randn(64, 64, device=dev)
                c = a @ b
                torch.cuda.synchronize()
                print("Small GPU matmul successful.")
            else:
                print("CUDA not available.")
        except Exception as e:
            print("Error during brief check:", e)
        return

    # Full tests
    cpu_gpu_matmul_test(device=args.device, size=args.size, runs=args.runs, brief=args.brief)
    small_model_train_step(device=args.device, batch_size=args.batch, brief=args.brief)
    multi_gpu_test()


if __name__ == "__main__":
    main()
