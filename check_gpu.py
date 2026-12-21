"""Quick GPU sanity check: is PyTorch a CUDA build, can it see the GPU, does fp16 matmul work,
how fast is it, and is Triton importable. Exit code 1 if PyTorch can't use the GPU.

  python check_gpu.py
"""
import sys
import time

import torch

print(f"python {sys.version.split()[0]} | torch {torch.__version__} | CUDA build: {torch.version.cuda}")
if not torch.cuda.is_available():
    print("CUDA available: False -- PyTorch can't use the GPU (CPU-only build, or a driver problem).")
    sys.exit(1)

props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | {props.total_memory / 2**30:.1f} GB | compute capability {props.major}.{props.minor}")

n = 4096
x = torch.randn(n, n, device="cuda", dtype=torch.float16)
y = x @ x                                   # warm-up (cuBLAS picks its kernel on the first call)
torch.cuda.synchronize()
reps = 20
start = time.perf_counter()
for _ in range(reps):
    y = x @ x
torch.cuda.synchronize()
seconds = (time.perf_counter() - start) / reps
assert torch.isfinite(y).all(), "matmul produced inf/nan"
print(f"fp16 matmul {n}x{n}: {2 * n**3 / seconds / 1e12:.1f} TFLOPS")

try:
    import triton
    print(f"triton {triton.__version__}")
except ImportError:
    print("triton: not installed (the custom kernels will be skipped)")
