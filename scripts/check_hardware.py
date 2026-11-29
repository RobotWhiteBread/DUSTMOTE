import subprocess
import sys

def check_nvidia_smi():
    print("--- nvidia-smi ---")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True
        )
        print(out.strip())
    except Exception as e:
        print(f"nvidia-smi failed: {e}")

def check_torch():
    print("\n--- PyTorch / CUDA ---")
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available:  {torch.cuda.is_available()}")
        print(f"CUDA version:    {torch.version.cuda}")
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"Device {idx}:        {props.name} ({vram_gb:.2f} GB VRAM)")
            print(f"Compute cap:     {props.major}.{props.minor}")
            # Quick allocation test
            x = torch.randn((1024, 1024), device="cuda")
            print(f"Tensor test:     OK ({x.device})")
        else:
            print("WARNING: PyTorch cannot see CUDA. Check your torch+cuXXX wheel install.")
    except ImportError:
        print("PyTorch is not installed in this environment.")

if __name__ == "__main__":
    print(f"Python: {sys.version.split()[0]}\n")
    check_nvidia_smi()
    check_torch()
