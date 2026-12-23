"""Reuse immutable PPP pilot features within one row batch, including frozen heads."""

from copy import copy

import torch


def evaluate(model, rows, left, theta, chart=None):
    """Re-evaluate every nonlinear readout, sharing only its row-dependent inputs."""
    layers = []
    while hasattr(model, "left_map"):
        layers.append(model)
        model = model.model
        if chart is not None:
            chart = chart.base

    # A call-local view keeps the checkpoint, registered modules and other calls intact.
    source = copy(model.source)
    side = "electronic" if left else "vibration"
    features = getattr(source, side)(rows)
    emission = source.emission(rows, left)
    object.__setattr__(source, side, lambda _: features)
    object.__setattr__(source, "emission", lambda *_: emission)
    profiles = model.profiles
    extra = profiles.left(rows) if left else profiles.right(rows)

    def values(t):
        core = source._columns(rows, left, t[: model.offset])
        aux = extra if left else extra * t[model.offset :][profiles.idx]
        return torch.cat([core, aux], 1)

    # Every head depends on the earlier heads at its own frozen readout.
    # Evaluate earlier maps only once, without traversing a binary recursion tree.
    heads = []

    def scaled(t):
        return [head if left else head * t[sl] for head, sl in heads]

    for layer in reversed(layers):
        inputs = torch.cat([values(layer.anchor), *scaled(layer.anchor)], 1)
        mapped = inputs @ (layer.left_map if left else layer.right_map)
        heads.append((mapped, slice(layer.size, layer.size + mapped.shape[1])))

    if chart is None:
        return torch.cat([values(theta), *scaled(theta)], 1)
    view = copy(chart.base)
    view.model = source
    return torch.cat([view.factor(rows, left), extra, *[h for h, _ in heads]], 1)
