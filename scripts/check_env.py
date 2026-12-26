"""Check the Python runtime, detector imports and device operations without weights."""
import argparse
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
import platform
import sys


# Distribution names can differ from their Python import names.
IMPORTS = {
    "numpy": "numpy",
    "pillow": "PIL.Image",
    "einops": "einops",
    "scikit-learn": "sklearn.metrics",
    "timm": "timm.models.vision_transformer",
    "transformers": "transformers",
    "pyyaml": "yaml",
    "torch": "torch",
    "torchvision": "torchvision",
    "flash-attn": "flash_attn.modules.mha",
    "mamba-ssm": "mamba_ssm.ops.selective_scan_interface",
}
EXPLANATION_IMPORTS = {
    "peft": "peft",
    "accelerate": "accelerate",
    "safetensors": "safetensors.torch",
    "sentencepiece": "sentencepiece",
    "protobuf": "google.protobuf",
}
REFERENCE = {"torch": "2.1.2", "torchvision": "0.16.2", "flash-attn": "2.5.7", "mamba-ssm": "2.2.4"}


def check_imports(explanation=False):
    try:
        from packaging.requirements import Requirement
    except ImportError:
        print("FAIL  Install packaging to check version requirements.")
        return False
    root = Path(__file__).resolve().parents[1]
    paths = [root / "requirements.txt"]
    imports = IMPORTS.copy()
    if explanation:
        paths.append(root / "requirements-explanation.txt")
        imports.update(EXPLANATION_IMPORTS)
    specs = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith(("#", "-r ")):
                req = Requirement(line)
                specs[req.name.lower()] = req.specifier
    ok = True
    for name, module in imports.items():
        try:
            installed = version(name)
            import_module(module)
        except Exception as exc:
            print(f"FAIL  {name} import ({type(exc).__name__})")
            ok = False
            continue
        if name in specs and installed not in specs[name]:
            print(f"FAIL  {name} {installed} requires {specs[name]}")
            ok = False
        elif name in REFERENCE and installed.split("+")[0] != REFERENCE[name]:
            print(f"WARN  {name} {installed} (reference {REFERENCE[name]})")
        else:
            print(f"OK    {name} {installed}")
    return ok


def check_device(torch, device):
    from flash_attn.modules.mha import MHA
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

    scan = selective_scan_fn if device == "cuda" else selective_scan_ref
    with torch.inference_mode():
        x = torch.ones(1, 8, 4, device=device)
        a = -torch.ones(8, 2, device=device)
        b = torch.ones(1, 2, 4, device=device)
        y = scan(x, x, a, b, b)
        z = MHA(embed_dim=8, num_heads=2).to(device).eval()(y.transpose(1, 2).contiguous())
        if z.shape != (1, 4, 8) or not torch.isfinite(z).all().item():
            raise RuntimeError("Invalid operator output")
    print(f"OK    {device.upper()} selective scan and attention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="Fail when CUDA is unavailable")
    parser.add_argument("--explanation", action="store_true", help="Include language dependencies")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        print("FAIL  Use Python 3.10 or later.")
        return 1
    print(f"OK    Python {platform.python_version()}")
    imports_ok = check_imports(args.explanation)
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"INFO  PyTorch CUDA build {torch.version.cuda or 'none'}")
        if not cuda:
            print("FAIL  CUDA required" if args.require_cuda else "SKIP  CUDA unavailable")
        if not imports_ok:
            return 1
        check_device(torch, "cuda" if cuda else "cpu")
    except Exception as exc:
        print(f"FAIL  Device or operator check ({type(exc).__name__})")
        return 1
    return int(args.require_cuda and not cuda)


if __name__ == "__main__":
    sys.exit(main())
