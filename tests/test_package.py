"""Check the installed distribution and its hardware-independent import."""

import subprocess
import sys
from pathlib import Path


def test_native_manifest_checks_abi_and_loaded_identity(tmp_path, monkeypatch):
    import json
    import sysconfig
    from importlib.metadata import version

    import pytest
    import torch

    from nqs_torch import _native
    from nqs_torch._native.build import _sources

    assert {p.name for p in set(_sources("modern")) - set(_sources("legacy"))} == {
        "cholesky_bindings.cpp",
        "cholesky_panel.cu",
        "weighted_cofactors.cu",
    }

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
        "sources": {source.name: _native._sha256(source) for source in _sources("legacy")},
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
import nqs_torch.pyscf as integrals
import json
import sys
from pathlib import Path
from nqs_torch._pyscf.ao2mo import integrals as original
from nqs_torch.local_energy import local_energy
from nqs_torch.runtime import runtime_info
report = json.loads(json.dumps(runtime_info()))
assert report['device'] == "cpu" and report['nqs_torch'] == version("nqs-torch")
assert report['native_family'] is None and report['capability'] is None
assert Path(nqs_torch.__file__).with_name("py.typed").is_file()
assert all(getattr(integrals, name) is getattr(original, name) for name in integrals.__all__)
assert nqs_torch.local_energy is local_energy
assert version("nqs-torch")
assert not any(
    name.partition(".")[0] in {"pyscf", "block2", "pyblock2", "quimb", "symmray", "triton"}
    or name.startswith(("nqs_torch._kernels", "nqs_torch._native"))
    for name in sys.modules
)
torch = sys.modules.get("torch")
assert torch is None or not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_collection_keeps_accelerator_idle():
    code = """
import pytest
import torch
from torch.utils import cpp_extension

def unexpected(*args, **kwargs):
    raise AssertionError("test collection must not initialize CUDA or compile a native extension")

torch.cuda._lazy_init = cpp_extension.load = cpp_extension.load_inline = unexpected
status = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "tests"])
assert not torch.cuda.is_initialized()
raise SystemExit(status)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
