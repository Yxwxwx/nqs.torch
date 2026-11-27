"""Check the installed distribution and its hardware-independent import."""

import subprocess
import sys


def test_package_import_without_gpu():
    code = """
from importlib.metadata import version
import nqs_torch
import sys
from nqs_torch.local_energy import local_energy
assert nqs_torch.local_energy is local_energy
assert version("nqs-torch")
assert not any(name.startswith(("nqs_torch._kernels", "nqs_torch._native")) for name in sys.modules)
torch = sys.modules.get("torch")
assert torch is None or not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
