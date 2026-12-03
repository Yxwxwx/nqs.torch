"""Generate the native compilation database for clangd and clang-tidy."""

import argparse
import json
import os
import sysconfig
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, include_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda-arch", default="sm_70", help="CUDA architecture for parsing kernels"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "csrc"
    common = [
        "clang++",
        "-std=c++20",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
    ]
    for directory in [*include_paths(), sysconfig.get_path("include")]:
        common.extend(("-isystem", directory))
    toolkit = os.environ.get("CUDA_HOME") or CUDA_HOME
    if toolkit is None:
        print(
            "Generating C++ and header entries only. Load the CUDA toolkit and rerun for .cu files."
        )
    commands = []
    for path in sorted((root / "cuda").rglob("*")):
        if path.suffix not in (".cpp", ".cu", ".h"):
            continue
        flags = ["-x", "c++-header"] if path.suffix == ".h" else []
        if path.suffix == ".cu":
            if toolkit is None:
                continue
            flags = [
                f"--cuda-path={Path(toolkit).resolve()}",
                f"--cuda-gpu-arch={args.cuda_arch}",
                "--cuda-host-only",
            ]
        commands.append(
            {
                "directory": str(root),
                "file": str(path),
                "arguments": [*common, *flags, "-c", str(path)],
            }
        )
    output = root / "compile_commands.json"
    output.write_text(json.dumps(commands, indent=2) + "\n")
    print(f"{output} ({len(commands)} files)")


if __name__ == "__main__":
    main()
