import platform
import sys

import torch


def get_device_info():
    mps_backend = getattr(torch.backends, "mps", None)
    mps_built = bool(mps_backend and mps_backend.is_built())
    mps_available = bool(mps_backend and mps_backend.is_available())

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "cuda_available": torch.cuda.is_available(),
    }


def select_device(prefer_mps=True, prefer_cuda=True):
    info = get_device_info()

    if prefer_mps and info["mps_available"]:
        return torch.device("mps")
    if prefer_cuda and info["cuda_available"]:
        return torch.device("cuda")
    return torch.device("cpu")


def mps_status_message(info=None):
    info = info or get_device_info()
    if info["mps_available"]:
        return "MPS is available and will be used."
    if info["mps_built"] and not info["mps_available"]:
        return (
            "PyTorch was built with MPS support, but this runtime cannot use it. "
            "Check macOS version, Apple Silicon native Python/kernel usage, and local environment."
        )
    return "This PyTorch build does not include MPS support."
