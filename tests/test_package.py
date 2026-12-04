"""Check the installed distribution and its hardware-independent import."""

import subprocess
import sys


def test_native_manifest_checks_abi_and_loaded_identity(tmp_path, monkeypatch):
    import json
    import sysconfig
    from importlib.metadata import version

    import pytest
    import torch

    from nqs_torch import _native
    from nqs_torch._native.build import _sources

    path = tmp_path / "manifest.json"
    library = tmp_path / f"_operators{sysconfig.get_config_var('EXT_SUFFIX')}"
    library.write_bytes(b"one")
    manifest = {
        "schema": _native._SCHEMA,
        "operator_abi": _native._OPERATOR_ABI,
        "family": "legacy",
        "namespace": "nqs_torch_simt_legacy",
        "core": version("nqs-torch"),
        "abi": _native._abi(),
        "cubins": ["70"],
        "ptx": [],
        "elf": {"symbol_versions": ["GLIBC_2.2.5"]},
        "sources": {source.name: _native._sha256(source) for source in _sources()},
        "library_sha256": _native._sha256(library),
    }
    calls = []
    monkeypatch.setattr(torch.ops, "load_library", calls.append)
    monkeypatch.setattr(_native, "_manifest_path", lambda family: path)
    monkeypatch.setattr(_native, "_LOADED", {})
    monkeypatch.setattr(_native.os, "confstr", lambda _: "glibc 2.39", raising=False)
    for changes, error in (
        ({"abi": {}}, "abi mismatch"),
        ({"cubins": ["80"]}, "cubins mismatch"),
        ({"library_sha256": "wrong"}, "checksum mismatch"),
        ({"sources": {}}, "sources differ"),
        ({"elf": {"symbol_versions": ["GLIBC_999.0"]}}, "requires glibc 999.0"),
    ):
        path.write_text(json.dumps(manifest | changes))
        with pytest.raises(RuntimeError, match=error):
            _native.load_native_family("legacy")
    assert calls == []
    path.write_text(json.dumps(manifest))
    assert _native.load_native_family("legacy") is _native.load_native_family("legacy")
    assert calls == [str(library)]
    library.write_bytes(b"two")
    path.write_text(json.dumps(manifest | {"library_sha256": _native._sha256(library)}))
    with pytest.raises(RuntimeError, match="different legacy"):
        _native.load_native_family("legacy")
    assert calls == [str(library)]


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
