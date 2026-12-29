"""Resolve optional operations supplied by an object or a registered adapter."""

from functools import partial, singledispatch, wraps
from inspect import getattr_static
from typing import Callable, Concatenate, Protocol, cast


class _Operation[**P, T](Protocol):
    """Callable with the registered adapter operations attached by the decorator."""

    __name__: str
    register: Callable
    implementation: Callable[[type], Callable]
    resolve: Callable[[object], Callable[P, T] | None]

    def __call__(self, model: object, *args: P.args, **kwargs: P.kwargs) -> T | None: ...


def _operation[**P, T](
    function: Callable[Concatenate[Callable, P], T],
) -> _Operation[P, T]:
    """Resolve once, including before a caller allocates optional workspace."""
    registry = singledispatch(function)
    bind = cast(Callable[..., T], function)

    def resolve(model):
        adapter = registry.dispatch(type(model))
        if adapter is function:
            method = getattr(model, function.__name__, None)
            # A proxy may forward a method even when it changes the underlying operation.
            if (
                getattr(method, "__self__", model) is not model
                and getattr_static(model, function.__name__, None) is None
            ):
                return None
        else:
            method = partial(adapter, model)
        return None if method is None else partial(bind, method)

    @wraps(function)
    def call(model, *args, **kwargs):
        method = resolve(model)
        return None if method is None else method(*args, **kwargs)

    operation = cast(_Operation[P, T], call)
    operation.implementation = registry.dispatch
    operation.register = registry.register
    operation.resolve = resolve
    return operation
