from collections.abc import Callable

from torch import Tensor


def required[T](value: T | None) -> T:
    """Require the optional result exercised by this fixture."""
    assert value is not None
    return value


def output_hook(transform: Callable[[Tensor], Tensor]):
    """Adapt a tensor transform to the three-argument PyTorch hook."""

    def hook(module, args, output: Tensor) -> Tensor:
        return transform(output)

    return hook
