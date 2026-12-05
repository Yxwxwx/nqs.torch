"""Executable boundaries for the package, native sources, and public guides."""

import ast
import re
import tokenize
import tomllib
from importlib.util import resolve_name
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
PACKAGE = SOURCE / "nqs_torch"
DOMAINS = {
    "checkpoint",
    "driver",
    "estimator",
    "exact",
    "gradient",
    "hamiltonian",
    "local_energy",
    "logging",
    "models",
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
        self.package = ".".join(path.relative_to(SOURCE).parent.parts)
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
            elif target == "_pyscf" and layer != "_pyscf":
                reason = "core cannot depend on its PySCF integration"
            elif name.startswith("torch.utils.cpp_extension") and layer != "_native":
                reason = "native build entry points belong in _native"
            elif layer == "hamiltonian" and target in {
                "models",
                "sampler",
                "gradient",
                "optimizer",
                "estimator",
                "vqs",
                "driver",
            }:
                reason = "Hamiltonian construction is independent of the VMC workflow"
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


def test_public_documentation_targets():
    docs = ROOT / "docs"
    english = {path.name for path in docs.glob("*.md")}
    chinese = {path.name for path in (docs / "zh").glob("*.md")}
    assert chinese == english | {"README.zh-CN.md"}

    failures = []
    project_url = "https://github.com/Yxwxwx/nqs.torch/blob/main/"
    for doc in [ROOT / "README.md", *sorted(docs.rglob("*.md"))]:
        for destination in re.findall(r"\]\(([^)\s]+)\)", doc.read_text()):
            if destination.startswith(project_url):
                base, destination = ROOT, destination.removeprefix(project_url)
            else:
                base = doc.parent
            url = urlsplit(destination)
            if not url.scheme and not url.netloc and url.path:
                target = base / unquote(url.path)
                if not target.is_file():
                    failures.append(f"{doc.relative_to(ROOT)}: {destination}")
    assert not failures, "\n".join(failures)
