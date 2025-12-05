#!/usr/bin/env python3
"""
tensorflow_test.py
Simple TensorFlow CUDA test script

Features:
- Prints TensorFlow/CUDA environment
- Tests CPU vs GPU operations for correctness and timing
- Runs a single forward/backward training step on a small model
- Tests device-to-device copy if multiple GPUs available

Usage:
    python tensorflow_test.py --brief
    python tensorflow_test.py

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


def device_info():
    try:
        import tensorflow as tf
    except Exception:
        print("TensorFlow is not installed. Install it to run CUDA tests.")
        print("See https://www.tensorflow.org/install")
        sys.exit(1)

    print_header("Environment")
    print(f"TensorFlow: {tf.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Physical GPUs: {len(gpus)}")
    if gpus:
        try:
            from tensorflow.python.client import device_lib
            local_devs = device_lib.list_local_devices()
            for d in local_devs:
                if d.device_type == "GPU":
                    print(f"  {d.name}: {d.device_type}, memory_limit={d.memory_limit}")
        except Exception:
            for i, g in enumerate(gpus):
                print(f"  GPU:{i}: {g}")
    else:
        print("No GPUs found or TensorFlow not built with CUDA support.")


def time_op(op, warmups=3, runs=10):
    import statistics
    times = []
    for _ in range(warmups):
        op()
    for _ in range(runs):
        t0 = time.perf_counter()
        op()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return statistics.mean(times), statistics.stdev(times) if len(times) > 1 else 0.0


def cpu_gpu_matmul_test(device: str = "GPU:0", size: int = 1024, runs: int = 5, brief: bool = False):
    import numpy as np
    import tensorflow as tf

    print_header("Matrix multiply correctness & timing (TensorFlow)")
    print(f"Matrix size: {size}x{size}")
    a_cpu = tf.random.normal([size, size], dtype=tf.float32)
    b_cpu = tf.random.normal([size, size], dtype=tf.float32)

    # CPU reference
    with tf.device("CPU:0"):
        print("Computing CPU matmul...")
        t0 = time.perf_counter()
        c_cpu = tf.matmul(a_cpu, b_cpu)
        # Force sync and materialization of the result
        c_cpu.numpy()
        t1 = time.perf_counter()
        cpu_ms = (t1 - t0) * 1000.0
        print(f"CPU time: {cpu_ms:.2f} ms")

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("No GPUs available; skipping GPU tests.")
        return

    dev_str = f"/{device}" if not device.startswith("/") else device
    # Create device-local tensors to prevent host->device transfer in each timing run
    with tf.device(dev_str):
        a_gpu_local = tf.identity(a_cpu)
        b_gpu_local = tf.identity(b_cpu)
    def matmul_op():
        with tf.device(dev_str):
            out = tf.matmul(a_gpu_local, b_gpu_local)
            # `.numpy()` ensures the op completes before measuring time
            out.numpy()

    mean_ms, std_ms = time_op(matmul_op, warmups=2, runs=runs)
    print(f"GPU matmul mean: {mean_ms:.2f} ms  (std: {std_ms:.2f} ms) on {device}")

    # Check correctness: compute on GPU and move to CPU for comparison
    with tf.device(dev_str):
        a_gpu = tf.identity(a_cpu)
        b_gpu = tf.identity(b_cpu)
        c_gpu_tensor = tf.matmul(a_gpu, b_gpu)
    c_gpu = c_gpu_tensor.numpy()
    max_err = float(np.max(np.abs(c_cpu.numpy() - c_gpu)))
    print(f"Max abs error CPU vs GPU: {max_err:e}")
    if max_err < 1e-4:
        print("Result check: OK")
    else:
        print("Result check: WARNING — results differ more than expected")


def small_model_train_step(device: str = "GPU:0", batch_size: int = 64, brief: bool = False):
    import tensorflow as tf

    print_header("Small model forward/backward test (TensorFlow)")
    gpus = tf.config.list_physical_devices("GPU")
    dev = f"/{device}" if gpus else "/CPU:0"
    with tf.device(dev):
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(512, activation="relu", input_shape=(1024,)),
            tf.keras.layers.Dense(10),
        ])
        optimizer = tf.keras.optimizers.SGD(learning_rate=1e-2)
        x = tf.random.normal([batch_size, 1024])
        target = tf.random.uniform([batch_size], maxval=10, dtype=tf.int32)

    def train_step():
        with tf.device(dev):
            with tf.GradientTape() as tape:
                logits = model(x, training=True)
                loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(target, logits, from_logits=True))
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return float(loss)

    print("Running single train step to validate forward & backward...")
    t0 = time.perf_counter()
    loss = train_step()
    t1 = time.perf_counter()
    ms = (t1 - t0) * 1000.0
    print(f"One train step: loss={loss:.4f} — time: {ms:.2f} ms on {dev}")


def multi_gpu_test():
    import tensorflow as tf
    import numpy as np
    gpus = tf.config.list_physical_devices("GPU")
    if len(gpus) < 2:
        print("Less than 2 GPUs detected — skipping multi-GPU device-to-device transfers.")
        return
    print_header("Multi-GPU device-to-device test (TensorFlow)")
    with tf.device("/GPU:0"):
        a0 = tf.random.normal([1024, 1024])
    t0 = time.perf_counter()
    with tf.device("/GPU:1"):
        a1 = tf.identity(a0)
    t1 = time.perf_counter()
    copy_ms = (t1 - t0) * 1000.0
    t2 = time.perf_counter()
    with tf.device("/GPU:0"):
        b0 = tf.identity(a1)
    t3 = time.perf_counter()
    copy_back_ms = (t3 - t2) * 1000.0
    print(f"Device0->Device1 copy time: {copy_ms:.2f} ms; back: {copy_back_ms:.2f} ms")
    diff_max = float(np.max(np.abs(a0.numpy() - b0.numpy())))
    print(f"Max abs diff after roundtrip: {diff_max:e}")


def main():
    parser = argparse.ArgumentParser(description="TensorFlow CUDA test script")
    parser.add_argument("--size", type=int, default=1024, help="matrix size (N x N)")
    parser.add_argument("--device", type=str, default="GPU:0", help="device to test: GPU:0, GPU:1, CPU:0")
    parser.add_argument("--batch", type=int, default=64, help="batch size for small model training step")
    parser.add_argument("--runs", type=int, default=5, help="number of matmul runs for timing")
    parser.add_argument("--brief", action="store_true", help="brief output (fewer prints)")
    args = parser.parse_args()

    device_info()
    if args.brief:
        print_header("Quick TF GPU check (brief)")
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            with tf.device('/GPU:0'):
                a = tf.random.normal([64, 64])
                b = tf.random.normal([64, 64])
                c = tf.matmul(a, b)
                print('Small GPU matmul successful.')
        else:
            print('No GPU present.')
        return

    # Full tests
    cpu_gpu_matmul_test(device=args.device, size=args.size, runs=args.runs, brief=args.brief)
    small_model_train_step(device=args.device, batch_size=args.batch, brief=args.brief)
    multi_gpu_test()


if __name__ == "__main__":
    main()
