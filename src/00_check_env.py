"""Verify local RTX 5060 Blackwell environment, installed packages, bf16 and AdamW8bit."""

import sys
import torch


def check_packages() -> None:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    pkgs = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("peft", "peft"),
        ("bitsandbytes", "bitsandbytes"),
        ("accelerate", "accelerate"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("openpyxl", "openpyxl"),
        ("scipy", "scipy"),
        ("sklearn", "sklearn"),
        ("sentencepiece", "sentencepiece"),
        ("protobuf", "google.protobuf"),
        ("POT (ot)", "ot"),
    ]
    for label, mod_name in pkgs:
        try:
            mod = __import__(mod_name, fromlist=["__version__"])
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {label:16s}: {ver}")
        except Exception as exc:
            print(f"  [FAIL] {label:14s}: {type(exc).__name__}: {exc}")


def check_cuda_and_smoke() -> None:
    print("\n=== CUDA & GPU Diagnostics ===")
    avail = torch.cuda.is_available()
    print(f"cuda.is_available : {avail}")
    if not avail:
        print("[ERROR] CUDA is not available!")
        return

    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"device_count      : {torch.cuda.device_count()}")
    print(f"device_name       : {torch.cuda.get_device_name(0)}")
    print(f"device_capability : {torch.cuda.get_device_capability(0)}")
    print(f"bf16_supported    : {torch.cuda.is_bf16_supported()}")
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"VRAM free / total : {free_b / 1e9:.2f} GB / {total_b / 1e9:.2f} GB")

    # Smoke Test 1: bf16 autocast + standard torch.optim.AdamW
    print("\n=== Smoke Test 1: bf16 + torch.optim.AdamW ===")
    try:
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 512),
            torch.nn.GELU(),
            torch.nn.Linear(512, 2),
        ).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randn(8, 256, device="cuda")
        y = torch.randn(8, 2, device="cuda")
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
            loss = torch.nn.functional.mse_loss(out, y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        print(f"  [PASS] bf16 + AdamW loss={loss.item():.4f}")
    except Exception as exc:
        print(f"  [FAIL] bf16 + AdamW: {type(exc).__name__}: {exc}")

    # Smoke Test 2: bf16 autocast + bitsandbytes.optim.AdamW8bit
    print("\n=== Smoke Test 2: bf16 + bitsandbytes.optim.AdamW8bit ===")
    try:
        import bitsandbytes as bnb

        model = torch.nn.Sequential(
            torch.nn.Linear(256, 512),
            torch.nn.GELU(),
            torch.nn.Linear(512, 2),
        ).cuda()
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
        x = torch.randn(8, 256, device="cuda")
        y = torch.randn(8, 2, device="cuda")
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
            loss = torch.nn.functional.mse_loss(out, y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        print(f"  [PASS] bf16 + AdamW8bit loss={loss.item():.4f}")
    except Exception as exc:
        print(f"  [WARN/FAIL] bf16 + AdamW8bit: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    check_packages()
    check_cuda_and_smoke()
