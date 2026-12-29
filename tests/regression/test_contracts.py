"""Package layout, public documentation, native builds and import boundaries."""

import ast
import re
import subprocess
import sys
import tokenize
import tomllib
from importlib.util import resolve_name
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src"
PACKAGE = SOURCE / "nqs_torch"
DOMAINS = {
    "checkpoint",
    "driver",
    "dynamics",
    "estimator",
    "exact",
    "gradient",
    "hamiltonian",
    "local_energy",
    "logging",
    "models",
    "objective",
    "optimizer",
    "sampler",
    "vqs",
}


# These adapters recognize an existing domain capability before capturing a CUDA graph.
GRAPH_ADAPTERS = {
    "_kernels/native/cuda/_graph.py": {"models"},
    "_kernels/native/cuda/local_energy/wavefunction_graph.py": {"models"},
    "_kernels/native/cuda/sampler_graph.py": {"models", "sampler"},
}
NATIVE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp"}


class ImportEdges(ast.NodeVisitor):
    """Read normal and relative imports, including ones deferred until execution."""

    def __init__(self, path):
        self.package = (
            ".".join(path.parent.relative_to(SOURCE).parts) if path.is_relative_to(SOURCE) else ""
        )
        self.deferred = False
        self.edges = []
        self.visit(ast.parse(path.read_text(), filename=str(path)))

    def visit_Import(self, node):
        self.edges.extend((node.lineno, alias.name, self.deferred) for alias in node.names)

    def visit_ImportFrom(self, node):
        name = node.module or ""
        module = resolve_name("." * node.level + name, self.package) if node.level else name
        self.edges.extend(
            (node.lineno, f"{module}.{alias.name}", self.deferred) for alias in node.names
        )

    def visit_If(self, node: ast.If):
        if isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            previous, self.deferred = self.deferred, True
            for statement in node.body:
                self.visit(statement)
            self.deferred = previous
            for statement in node.orelse:
                self.visit(statement)
        else:
            self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        previous, self.deferred = self.deferred, True
        self.generic_visit(node)
        self.deferred = previous

    visit_AsyncFunctionDef = visit_FunctionDef


def test_import_boundaries():
    failures = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE)
        layer = relative.parts[0]
        for lineno, name, deferred in ImportEdges(path).edges:
            library, _, inner = name.partition(".")
            target = inner.partition(".")[0] if library == "nqs_torch" else None
            if library == "pyscf" and layer != "_pyscf" or library in {"block2", "pyblock2"}:
                reason = "reference engines belong in the optional integration or reference process"
            elif target in {"pyscf", "_pyscf"} and layer not in {"pyscf.py", "_pyscf"}:
                reason = "core cannot depend on its PySCF integration"
            elif library in {"quimb", "symmray", "cotengra", "autoray"} and (
                not deferred
                or (layer != "_quimb" and relative.as_posix() != "models/tensor_network.py")
            ):
                reason = "tensor-network extras load lazily at the integration boundary"
            elif name.startswith("torch.utils.cpp_extension") and layer != "_native":
                reason = "native build entry points belong in _native"
            elif layer == "lattice.py" and library == "nqs_torch":
                reason = "lattice tools produce site pairs independently of physical models"
            elif target == "lattice" and layer in {"hilbert", "hamiltonian", "sampler", "vqs"}:
                reason = "core consumers accept ordinary site pairs without lattice assumptions"
            elif layer == "hilbert" and target in DOMAINS:
                reason = "Hilbert spaces are independent of their algorithm consumers"
            elif layer == "models" and target in {"hamiltonian", "driver", "dynamics", "objective"}:
                reason = "wavefunctions are independent of Hamiltonians, objectives, and VMC/TDVP drivers"
            elif layer == "gradient" and target in {"driver", "dynamics", "objective", "optimizer"}:
                reason = "derivative computation does not select an objective, training, or dynamics update"
            elif layer in {"sampler", "estimator"} and target in {
                "driver",
                "dynamics",
                "objective",
                "optimizer",
            }:
                reason = (
                    "sampling and estimation do not depend on objectives, optimizers, or drivers"
                )
            elif layer == "optimizer" and target in {
                "driver",
                "dynamics",
                "hamiltonian",
                "models",
                "objective",
            }:
                reason = "natural-gradient solvers consume numerical data and model capabilities"
            elif layer == "objective" and target in {"driver", "dynamics", "models"}:
                reason = (
                    "objectives remain independent of drivers, dynamics, and concrete model classes"
                )
            elif layer == "dynamics" and target in {"driver", "hamiltonian", "models"}:
                reason = "dynamics layers remain independent of drivers, Hamiltonians, and specific models"
            elif layer == "hamiltonian" and target in {
                "models",
                "sampler",
                "gradient",
                "objective",
                "optimizer",
                "estimator",
                "vqs",
                "driver",
                "dynamics",
            }:
                reason = "Hamiltonian construction is independent of the VMC/TDVP workflow"
            elif (
                layer == "_kernels"
                and target in DOMAINS
                and target not in GRAPH_ADAPTERS.get(relative.as_posix(), ())
            ):
                reason = "kernel implementations cannot depend on domain layers"
            elif (
                layer not in {"_kernels", "_native"}
                and (target in {"_kernels", "_native"} or library == "triton")
                and not deferred
            ):
                reason = "load the accelerator implementation lazily"
            else:
                continue
            failures.append(f"{relative}:{lineno}: {name}: {reason}")
    assert not failures, "\n".join(failures)


def python_lines(path):
    with path.open("rb") as source:
        return len(
            {
                line
                for token in tokenize.tokenize(source.readline)
                if token.type
                not in {
                    tokenize.ENCODING,
                    tokenize.ENDMARKER,
                    tokenize.INDENT,
                    tokenize.DEDENT,
                    tokenize.NEWLINE,
                    tokenize.NL,
                    tokenize.COMMENT,
                }
                for line in range(token.start[0], token.end[0] + 1)
                if token.string.split("\n")[line - token.start[0]].strip()
            }
        )


def native_lines(path):
    # Preserve strings containing comment markers. Remove C/C++ comments before counting.
    source = re.sub(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|//[^\n]*|/\*.*?\*/""",
        lambda match: match[1] or "\n" * match[0].count("\n"),
        path.read_text(),
        flags=re.DOTALL,
    )
    return sum(bool(line.strip()) for line in source.splitlines())


def test_native_layout_and_source_budget():
    csrc = ROOT / "csrc"
    assert not [
        path.relative_to(ROOT) for path in SOURCE.rglob("*") if path.suffix in NATIVE_SUFFIXES
    ], "native production files belong under csrc"
    native = {
        path
        for path in csrc.rglob("*")
        if path.suffix in NATIVE_SUFFIXES
        and not {"benchmarks", ".cache"}.intersection(path.relative_to(csrc).parts)
    }
    misplaced = sorted(
        path.relative_to(csrc)
        for path in native
        if len(path.relative_to(csrc).parts) != 3 or path.parent.name == "include"
    )
    assert not misplaced, misplaced
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = config["project"]
    for extra, family in {"sm70": "legacy", "sm80": "modern", "sm89": "modern"}.items():
        expected = f"nqs-torch-kernels-{family}=={project['version']}"
        assert project["optional-dependencies"][extra] == [expected], f"{extra} must pin {expected}"
    entries = config["tool"]["setuptools"]["data-files"]
    packaged = {
        source: destination
        for destination, sources in entries.items()
        for source in sources
        if Path(source).suffix in NATIVE_SUFFIXES
    }
    assert set(packaged) == {path.relative_to(ROOT).as_posix() for path in native}
    assert all(
        destination == f"share/nqs-torch/{Path(source).parent}"
        for source, destination in packaged.items()
    )
    cpp, python = sum(map(native_lines, native)), sum(map(python_lines, PACKAGE.rglob("*.py")))
    assert 5 * cpp <= cpp + python, f"native production source: {cpp}/{cpp + python} lines"


def markdown_anchors(path):
    """Index GitHub-style slugs for the headings used by the project guides."""
    anchors = set()
    fence = None
    for line in path.read_text().splitlines():
        stripped = line.lstrip()
        marker = re.match(r"(`{3,}|~{3,})", stripped)
        if marker:
            start = marker[1]
            if fence is None:
                fence = start
            elif start.startswith(fence) and not stripped[len(start) :].strip():
                fence = None
        elif fence is None and (heading := re.match(r"^ {0,3}#{1,6}[ \t]+(.+)", line)):
            slug = re.sub(r"[^\w -]", "", heading[1].lower().rstrip(" #")).replace(" ", "-")
            candidate, index = slug, 1
            while candidate in anchors:
                candidate = f"{slug}-{index}"
                index += 1
            anchors.add(candidate)
    return anchors


def test_public_documentation_targets():
    docs = ROOT / "docs"
    english = {path.name for path in docs.glob("*.md")}
    chinese = {path.name for path in (docs / "zh").glob("*.md")}
    assert chinese == english | {"README.zh-CN.md"}

    failures = []
    project_url = "https://github.com/Yxwxwx/nqs.torch/blob/main/"
    readme = ROOT / "README.md"
    for doc in [readme, *sorted(docs.rglob("*.md"))]:
        for destination in re.findall(r"\]\(([^)\s]+)\)", doc.read_text()):
            if destination.startswith(project_url):
                base, destination = ROOT, destination.removeprefix(project_url)
            else:
                base = doc.parent
                link = urlsplit(destination)
                if doc == readme and link.path and not link.scheme and not link.netloc:
                    failures.append(f"README.md: PyPI requires an absolute URL for {destination}")
            url = urlsplit(destination)
            if not url.scheme and not url.netloc:
                target = base / unquote(url.path) if url.path else doc
                if not target.is_file():
                    failures.append(f"{doc.relative_to(ROOT)}: {destination}")
                elif (
                    url.fragment
                    and target.suffix == ".md"
                    and unquote(url.fragment) not in markdown_anchors(target)
                ):
                    failures.append(f"{doc.relative_to(ROOT)}: missing heading in {destination}")
    assert not failures, "\n".join(failures)


def test_example_index_and_public_imports():
    examples = {path.name: path for path in (ROOT / "examples").glob("*.py")}
    for index in ("docs/README.md", "docs/zh/README.md"):
        links = re.findall(r"\]\((?:\.\./)+examples/([\w-]+\.py)\)", (ROOT / index).read_text())
        assert set(links) == examples.keys(), index
    for path in examples.values():
        for lineno, name, _ in ImportEdges(path).edges:
            assert not name.startswith("nqs_torch._"), f"{path.name}:{lineno} imports {name}"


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
        "tree_attention.cu",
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

class UnitBudget:
    def pytest_collection_finish(self, session):
        assert session.config.getini("testpaths") == ["tests/unit"]
        unit = [item for item in session.items if item.nodeid.startswith("tests/unit/")]
        assert 0 < len(unit) <= 170, f"{len(unit)} parameterized unit cases"
        assert len({item.path for item in unit}) <= 46
        assert not any(m.name in {"gpu", "distributed"} for item in unit for m in item.iter_markers())

torch.cuda._lazy_init = cpp_extension.load = cpp_extension.load_inline = unexpected
status = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "tests"], plugins=[UnitBudget()])
assert not torch.cuda.is_initialized()
raise SystemExit(status)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
