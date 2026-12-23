"""Check the Time-R1 laptop setup and save the result to results/setup_check.md."""

import importlib.metadata as metadata
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = ["torch", "numpy", "pandas", "scikit-learn", "transformers", "peft", "trl"]


def check_python():
    ok = sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix
    return ok, f"{platform.python_version()}, virtual environment: {sys.prefix != sys.base_prefix}"


def check_packages():
    found, missing = [], []
    for name in PACKAGES:
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            missing.append(name)
    return not missing, ", ".join(found) + (f"; missing: {', '.join(missing)}" if missing else "")


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        return False, "PyTorch cannot see the GPU"
    x = torch.randn(1000, 1000, device="cuda")
    (x @ x).sum().item()  # a real calculation, not only detection
    gpu = torch.cuda.get_device_properties(0)
    return True, f"{gpu.name}, {gpu.total_memory / 1024**3:.1f} GB"


def check_ram():
    import psutil

    memory = psutil.virtual_memory()
    free = memory.available / 1024**3
    return free >= 6, f"{free:.1f} GB free of {memory.total / 1024**3:.1f} GB (aim for 6 GB before running a model)"


def check_git():
    result = subprocess.run(
        ["git", "remote"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    linked = "origin" in result.stdout.split()
    return linked, "linked to GitHub" if linked else "no GitHub remote called origin"


def main():
    checks = {
        "Python": check_python,
        "Packages": check_packages,
        "GPU": check_gpu,
        "Free RAM": check_ram,
        "Git": check_git,
    }
    lines = ["# Setup check", "", "| Check | Result | Detail |", "| --- | --- | --- |"]
    for name, check in checks.items():
        try:
            ok, detail = check()
        except Exception as error:  # report every check, even if one breaks
            ok, detail = False, f"{type(error).__name__}: {error}"
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    report = "\n".join(lines) + "\n"
    output = ROOT / "results" / "setup_check.md"
    output.parent.mkdir(exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
