"""Check the installed distribution and its hardware-independent import."""

import subprocess
import sys


def test_package_import_without_gpu():
    code = """
from importlib.metadata import version
import nqs_torch
import sys
assert version("nqs-torch")
torch = sys.modules.get("torch")
assert torch is None or not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
