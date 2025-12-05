# PyTorch & TensorFlow CUDA Test

Small repository with scripts to validate CUDA support and run simple CPU vs GPU checks for both PyTorch and TensorFlow.

## Prerequisites
- Python 3.8+ (3.10/3.11 recommended)
- NVIDIA GPU drivers + CUDA toolkit if you plan to run GPU tests (see vendor docs)
- Pip or conda for installing Python packages

## Quick install (adjust based on your CUDA driver/desired build)

### PyTorch
- CPU-only (example):
```bash
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
- CUDA (example for CUDA 12.1):
```bash
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### TensorFlow
- CPU-only build (if you don't need GPU):
```bash
python -m pip install --upgrade pip
pip install tensorflow-cpu
```
- GPU-enabled build (ensure your CUDA and cuDNN match TensorFlow's supported versions):
```bash
python -m pip install --upgrade pip
pip install tensorflow
```

### Install everything (requirements)
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the tests
```bash
# Quick brief checks
python pytorch_test.py --brief
python tensorflow_test.py --brief

# Full tests
python pytorch_test.py
python tensorflow_test.py

# Or via the Makefile (recommended for convenience)
make install   # install requirements
make pytorch   # run pytorch tests
make tf        # run tensorflow tests
make all       # run both tests
```

## Makefile
The `Makefile` provides convenient targets to install dependencies and run the tests. You can also set environment variables to use a specific Python binary or pip.

Targets:
- `make install` — install dependencies listed in `requirements.txt` (uses `PYTHON` and `PIP` environment variables if set):
	- Example: `PYTHON=python3.10 make install`
- `make pytorch` — run `pytorch_test.py`
- `make tf` — run `tensorflow_test.py`
- `make all` — run both tests
- `make help` — print help

Examples:
```bash
# Run PyTorch tests with a specific Python
PYTHON=python3.10 make pytorch

# Run install using pip from a different Python interpreter
PYTHON=python3.10 PIP='python3.10 -m pip' make install
```

Note: The Makefile is simple and meant for convenience on developer machines — for CI or reproducible builds prefer using virtual environments, pyproject tools, or conda.

## Script features
- Prints environment info (versions, GPU names, device counts)
- Matrix multiplication CPU vs GPU with timing and max-error verification
- Small single-step training test (forward + backward)
- Multi-GPU device-to-device copy test if multiple GPUs are present

## Notes & Troubleshooting
- If the scripts report "No GPU" or "CUDA not available", make sure your NVIDIA drivers are installed and that the installed library (PyTorch / TensorFlow) supports CUDA.
- For TensorFlow please ensure your installed TensorFlow version is compatible with your CUDA + cuDNN; visit https://www.tensorflow.org/install for the correct combination.
- If you need help interpreting output, paste the script output here and I can help interpret it.

License: MIT
