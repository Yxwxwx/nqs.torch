"""Immutable wavefunction precision requests and their checkpoint representation."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Self

import torch

_DTYPES = {"reference": "reference", "float16": torch.float16, "float32": torch.float32}
_NAMES = {dtype: name for name, dtype in _DTYPES.items()}


def _validate_dtypes(value, derivative):
    if value not in _NAMES:
        raise ValueError("forward_dtype must be torch.float16, torch.float32 or 'reference'")
    if derivative not in (torch.float32, "reference"):
        raise ValueError("derivative_dtype must be torch.float32 or 'reference'")


@dataclass(frozen=True, slots=True)
class PrecisionPolicy:
    """Precision of declared network regions during evaluation and derivative replay.

    The native dtype is preserved outside these regions, including in the parameters
    held by the optimizer. A module name denotes a registered computation boundary.
    """

    forward_dtype: torch.dtype | str = "reference"
    derivative_dtype: torch.dtype | str = "reference"
    on_unsupported: str = "fallback"
    on_failure: str = "error"
    _rules: tuple[tuple[str, torch.dtype | str, torch.dtype | str], ...] = ()
    _certified_projection: bool = False

    def __post_init__(self) -> None:
        _validate_dtypes(self.forward_dtype, self.derivative_dtype)
        if self.on_unsupported not in ("fallback", "error"):
            raise ValueError("on_unsupported must be 'fallback' or 'error'")
        if self.on_failure not in ("reference", "error"):
            raise ValueError("on_failure must be 'reference' or 'error'")
        if not isinstance(self._rules, tuple):
            raise TypeError("precision rules must be immutable")
        if not isinstance(self._certified_projection, bool):
            raise TypeError("certified projection requires a boolean request")
        if self._certified_projection and (
            self.forward_dtype != "reference" or self.derivative_dtype != "reference" or self._rules
        ):
            raise ValueError(
                "certified projection requires reference network and derivative precision"
            )
        paths = set()
        for rule in self._rules:
            if not isinstance(rule, tuple) or len(rule) != 3:
                raise ValueError("a precision rule requires a path and two role dtypes")
            path, value, derivative = rule
            if not isinstance(path, str) or not all(path.split(".")) or path in paths:
                raise ValueError(f"invalid or duplicate precision module path {path!r}")
            _validate_dtypes(value, derivative)
            paths.add(path)

    @classmethod
    def mixed(
        cls,
        *,
        forward_dtype: torch.dtype | str = torch.float16,
        derivative_dtype: torch.dtype | str = torch.float32,
        on_unsupported: str = "fallback",
        on_failure: str = "reference",
    ) -> Self:
        """Request FP16 dense value evaluation and FP32 network derivative replay."""
        return cls(forward_dtype, derivative_dtype, on_unsupported, on_failure)

    @classmethod
    def certified_projection(
        cls, *, on_unsupported: str = "fallback", on_failure: str = "reference"
    ) -> Self:
        """Opt in to bounded Slater projection on qualified FP64 NNBF layouts."""
        return cls(on_unsupported=on_unsupported, on_failure=on_failure, _certified_projection=True)

    def with_module(
        self,
        path: str,
        *,
        forward_dtype: torch.dtype | str | None = None,
        derivative_dtype: torch.dtype | str | None = None,
    ) -> Self:
        """Return a copy with explicit dtypes for one named module boundary."""
        rules = {name: (value, derivative) for name, value, derivative in self._rules}
        value, derivative = rules.get(path, (self.forward_dtype, self.derivative_dtype))
        rules[path] = (
            value if forward_dtype is None else forward_dtype,
            derivative if derivative_dtype is None else derivative_dtype,
        )
        return replace(self, _rules=tuple((name, *rule) for name, rule in sorted(rules.items())))

    def to_dict(self) -> dict[str, object]:
        """Return versioned, JSON-compatible numerical intent."""
        return {
            "version": 2 if self._certified_projection else 1,
            "forward_dtype": _NAMES[self.forward_dtype],
            "derivative_dtype": _NAMES[self.derivative_dtype],
            "on_unsupported": self.on_unsupported,
            "on_failure": self.on_failure,
            "modules": {path: [_NAMES[v], _NAMES[d]] for path, v, d in self._rules},
            **({"certified_projection": True} if self._certified_projection else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Restore numerical intent from its serialized form."""
        try:
            version = data["version"]
            if type(version) is not int or version not in (1, 2):
                raise ValueError("unsupported precision policy version")
            certified = version == 2
            if data.get("certified_projection", False) is not certified:
                raise ValueError("invalid certified projection request")
            forward, derivative = data["forward_dtype"], data["derivative_dtype"]
            unsupported, failure = data["on_unsupported"], data["on_failure"]
            modules = data["modules"]
            if (
                not isinstance(forward, str)
                or not isinstance(derivative, str)
                or not isinstance(unsupported, str)
                or not isinstance(failure, str)
                or not isinstance(modules, Mapping)
            ):
                raise ValueError("invalid serialized precision policy")
            return cls(
                _DTYPES[forward],
                _DTYPES[derivative],
                unsupported,
                failure,
                tuple((path, _DTYPES[v], _DTYPES[d]) for path, (v, d) in sorted(modules.items())),
                certified,
            )
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError("invalid serialized precision policy") from error


REFERENCE = PrecisionPolicy()


def as_policy(precision):
    if isinstance(precision, PrecisionPolicy):
        return precision
    if precision is None or precision == "reference":
        return REFERENCE
    if precision == "mixed":
        return PrecisionPolicy.mixed()
    raise ValueError("precision must be 'reference', 'mixed' or a PrecisionPolicy")
