"""Resolve optional operations supplied by an object or a registered adapter."""

from functools import partial, singledispatch, wraps
from inspect import getattr_static


def _operation(function):
    """Resolve once, including before a caller allocates optional workspace."""
    registry = singledispatch(function)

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
        return None if method is None else partial(function, method)

    @wraps(function)
    def call(model, *args, **kwargs):
        method = resolve(model)
        return None if method is None else method(*args, **kwargs)

    call.implementation = registry.dispatch
    call.register = registry.register
    call.resolve = resolve
    return call
