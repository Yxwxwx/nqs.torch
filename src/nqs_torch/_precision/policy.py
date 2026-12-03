"""Immutable wavefunction precision requests and their checkpoint representation."""

from dataclasses import dataclass, replace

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
    _rules: tuple = ()

    def __post_init__(self):
        _validate_dtypes(self.forward_dtype, self.derivative_dtype)
        if self.on_unsupported not in ("fallback", "error"):
            raise ValueError("on_unsupported must be 'fallback' or 'error'")
        if self.on_failure not in ("reference", "error"):
            raise ValueError("on_failure must be 'reference' or 'error'")
        if not isinstance(self._rules, tuple):
            raise TypeError("precision rules must be immutable")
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
        forward_dtype=torch.float16,
        derivative_dtype=torch.float32,
        on_unsupported="fallback",
        on_failure="reference",
    ):
        """Request FP16 dense value evaluation and FP32 network derivative replay."""
        return cls(forward_dtype, derivative_dtype, on_unsupported, on_failure)

    def with_module(self, path, *, forward_dtype=None, derivative_dtype=None):
        """Return a copy with explicit dtypes for one named module boundary."""
        rules = {name: (value, derivative) for name, value, derivative in self._rules}
        value, derivative = rules.get(path, (self.forward_dtype, self.derivative_dtype))
        rules[path] = (
            value if forward_dtype is None else forward_dtype,
            derivative if derivative_dtype is None else derivative_dtype,
        )
        return replace(self, _rules=tuple((name, *rule) for name, rule in sorted(rules.items())))

    def to_dict(self):
        """Return versioned, JSON-compatible numerical intent."""
        return {
            "version": 1,
            "forward_dtype": _NAMES[self.forward_dtype],
            "derivative_dtype": _NAMES[self.derivative_dtype],
            "on_unsupported": self.on_unsupported,
            "on_failure": self.on_failure,
            "modules": {path: [_NAMES[v], _NAMES[d]] for path, v, d in self._rules},
        }

    @classmethod
    def from_dict(cls, data):
        """Restore numerical intent from its serialized form."""
        try:
            if data["version"] != 1:
                raise ValueError("unsupported precision policy version")
            return cls(
                _DTYPES[data["forward_dtype"]],
                _DTYPES[data["derivative_dtype"]],
                data["on_unsupported"],
                data["on_failure"],
                tuple(
                    (path, _DTYPES[v], _DTYPES[d])
                    for path, (v, d) in sorted(data["modules"].items())
                ),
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
