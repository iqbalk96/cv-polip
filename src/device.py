"""Pemilihan perangkat otomatis: GPU (CUDA) jika ada, jika tidak CPU."""
import torch


def get_device(choice: str = "auto") -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            print("[!] CUDA diminta tetapi tidak tersedia, memakai CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe(device: torch.device) -> str:
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        return f"GPU: {p.name} ({p.total_memory / 1024**3:.1f} GB)"
    return "CPU"
