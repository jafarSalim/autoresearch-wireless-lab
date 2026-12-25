"""Picks where the models train: an NVIDIA or AMD GPU if PyTorch can see one, otherwise the CPU.

PyTorch's ROCm build exposes AMD GPUs through the same ``torch.cuda`` API, so one code path covers
both vendors; ``torch.version.hip`` tells them apart. Every experiment in this repository was run on
the CPU path (two cores, one thread per process), which is also the default for reproducibility.
"""
from __future__ import annotations

import os
import platform

import torch


def describe() -> dict:
    """What hardware the loop would use, for the ledger header."""
    info = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_backend"] = "rocm" if getattr(torch.version, "hip", None) else "cuda"
    return info


def pick(prefer: str = "auto") -> torch.device:
    """``auto``: GPU (CUDA or ROCm) when available, else CPU. ``cpu``/``gpu`` force a choice."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "gpu") and torch.cuda.is_available():
        return torch.device("cuda")          # ROCm builds also answer to "cuda"
    if prefer == "gpu":
        raise RuntimeError("no CUDA or ROCm device visible to PyTorch")
    return torch.device("cpu")


def backend_name(dev: torch.device) -> str:
    if dev.type == "cuda":
        return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    return "cpu"


def limit_threads(n: int = 1) -> None:
    """One thread per training process: with several processes on a small CPU this is both faster
    and makes runs bit-for-bit repeatable."""
    torch.set_num_threads(n)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
