"""Eligibility checks for optimizations that bypass module calls."""

from torch.nn.modules import module as nn_module


def has_plain_forward(model):
    """Prepared amplitudes are valid only for the original unhooked forward."""
    return (
        not nn_module._global_forward_hooks
        and not nn_module._global_forward_pre_hooks
        and not model._forward_hooks
        and not model._forward_pre_hooks
        and model._compiled_call_impl is None
        and "forward" not in vars(model)
    )


def has_plain_tree(model):
    """All descendant forwards must be safe to reuse or bypass."""
    return all(map(has_plain_forward, model.modules()))
