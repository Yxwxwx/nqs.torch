"""Semantic checkpoint identities, kept independent of the storage format."""

import json
from hashlib import sha256
from typing import Any

import torch

_FORMAT = "nqs-torch-vmc"
_VERSION = 2
_DYNAMICS_FORMAT = "nqs-torch-tdvp"
_DYNAMICS_VERSION = 2
_EXCITED_FORMAT = "nqs-torch-excited"
_EXCITED_VERSION = 2


def _module_identities(model) -> dict[str, Any]:
    """Collect explicit semantic architecture identities declared by submodules (e.g. MLPPhase)."""
    identities: dict[str, Any] = {}
    if not isinstance(model, torch.nn.Module):
        return identities
    for mod_name, mod in model.named_modules():
        fn = getattr(mod, "checkpoint_identity", None)
        if callable(fn):
            identities[mod_name] = fn()
    return identities


def _type_name(obj):
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _schema(mod):
    return [
        (key, tuple(value.shape), str(value.dtype))
        if isinstance(value, torch.Tensor)
        else (key, _type_name(value))
        for key, value in mod.state_dict().items()
    ]


def _identity(vmc, fingerprint):
    if not fingerprint:
        raise ValueError("supply a stable fingerprint for the operator and training inputs")
    model = vmc.state.model
    optimizer = vmc.optimizer
    identity = {
        "inputs": fingerprint,
        "model": _type_name(model),
        "model_state": _schema(model),
        "optimizer": _type_name(optimizer),
        "state": _type_name(vmc.state),
    }
    sampler = getattr(vmc.state, "sampler", None)
    if sampler is not None and hasattr(sampler, "checkpoint_metadata"):
        identity["sampler_metadata"] = dict(
            type=_type_name(sampler), config=sampler.checkpoint_metadata()
        )
    if hasattr(optimizer, "checkpoint_metadata"):
        metadata = optimizer.checkpoint_metadata()
        if metadata:
            identity["optimizer_metadata"] = metadata
    prec = getattr(vmc, "preconditioner", None)
    if prec is not None and getattr(prec, "damping_mode", "absolute") != "absolute":
        identity["damping_mode"] = prec.damping_mode
        identity["diag_shift"] = float(prec.diag_shift)
    if prec is not None and getattr(prec, "layer_groups", None) is not None:
        identity["layer_groups"] = prec.layer_groups
    if prec is not None and getattr(prec, "solver", None) == "lsmr":
        identity.update(solver=prec.solver, tolerance=prec.tolerance, max_steps=prec.max_steps)
    scale = getattr(prec, "phase_scale", 1.0)
    if scale != 1.0:
        identity["phase_scale"] = float(scale)
    mod_ids = _module_identities(model)
    if mod_ids:
        identity["module_identities"] = mod_ids
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _tdvp_identity(tdvp, fingerprint, *, version=_DYNAMICS_VERSION):
    if not fingerprint:
        raise ValueError("supply a stable fingerprint for the operator and dynamics inputs")
    model = tdvp.state.model
    identity = {
        "driver": "TDVP",
        "inputs": fingerprint,
        "model": _type_name(model),
        "model_state": _schema(model),
        "state": _type_name(tdvp.state),
        "propagation": tdvp.propagation,
        "tableau": tdvp.integrator.tableau.name,
        "adaptive": tdvp.integrator.adaptive,
        "active_layout": tdvp.layout.metadata()["active_entries"],
    }
    if version >= 2:
        mod_ids = _module_identities(model)
        if mod_ids:
            identity["module_identities"] = mod_ids
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _excited_identity(driver, fingerprint):
    from nqs_torch.optimizer import SR, MatrixFreeSR, MinSR

    if not fingerprint:
        raise ValueError("supply a stable fingerprint for the operator and excited-state inputs")
    model = driver.state.model
    refs = tuple(getattr(driver.objective, "references", ()))
    sharing = model.parameter_sharing_map() if hasattr(model, "parameter_sharing_map") else {}
    sampling = driver.state.sampling
    guide_obj = getattr(sampling, "guide", None)
    guide_id = None if guide_obj is None else _type_name(guide_obj)
    comp_w = getattr(sampling, "component_weights", None)
    comp_w_val = None if comp_w is None else [float(w) for w in comp_w]
    prec = getattr(driver, "preconditioner", None)
    prec_id = (
        None
        if prec is None
        else {
            # Checkpoints use the public optimizer namespace across implementation moves.
            "type": f"nqs_torch.optimizer.{type(prec).__name__}"
            if type(prec) in (SR, MinSR, MatrixFreeSR)
            else _type_name(prec),
            "diag_shift": getattr(prec, "diag_shift", None),
            "solver": getattr(prec, "solver", None),
            "gram_storage": getattr(prec, "gram_storage", None),
        }
    )
    if prec is not None and prec_id is not None and prec_id["solver"] == "lsmr":
        prec_id.update(tolerance=prec.tolerance, max_steps=prec.max_steps)
    if prec is not None and prec_id is not None and getattr(prec, "layer_groups", None) is not None:
        prec_id["layer_groups"] = prec.layer_groups
    if (
        prec is not None
        and prec_id is not None
        and getattr(prec, "damping_mode", "absolute") != "absolute"
    ):
        prec_id["damping_mode"] = prec.damping_mode
    if prec is not None and prec_id is not None and hasattr(prec, "checkpoint_metadata"):
        prec_id["metadata"] = prec.checkpoint_metadata()
    sched = getattr(driver.objective, "beta_schedule", None)
    fixed_betas = (
        None
        if sched is not None
        else (
            list(getattr(driver.objective, "_beta_tuple", ()))
            if hasattr(driver.objective, "_beta_tuple")
            else None
        )
    )
    identity = {
        "driver": "ExcitedVMC",
        "inputs": fingerprint,
        "model": _type_name(model),
        "model_state": _schema(model),
        "parameter_sharing": sharing,
        "optimizer": _type_name(driver.optimizer),
        "preconditioner": prec_id,
        "state": _type_name(driver.state),
        "sampling": _type_name(sampling),
        "sampling_mode": getattr(sampling, "mode", "exact"),
        "sampling_guide": guide_id,
        "sampling_guide_strength": getattr(sampling, "guide_strength", None),
        "sampling_component_weights": comp_w_val,
        "sampling_n_chains": getattr(sampling, "n_chains", None),
        "objective": _type_name(driver.objective),
        "objective_mode": getattr(driver.objective, "mode", None),
        "objective_fixed_betas": fixed_betas,
        "objective_has_beta_schedule": sched is not None,
        "energy_reduction": getattr(driver.objective, "energy_reduction", None),
        "n_references": len(refs),
        "reference_schemas": [_schema(r) for r in refs],
        "reference_fingerprints": [getattr(r, "fingerprint", None) for r in refs],
        "reference_log_scale_offsets": [float(getattr(r, "log_scale_offset", 0.0)) for r in refs],
    }
    mod_ids = _module_identities(model)
    if mod_ids:
        identity["module_identities"] = mod_ids
    precision = driver.state.precision_report()
    if precision is not None:
        identity["value_precision"] = precision["effective"]
    anchor_batches = getattr(sampling, "anchor_probe_batches", None)
    if anchor_batches is not None and int(anchor_batches) != 8:
        identity["sampling_anchor_probe_batches"] = int(anchor_batches)
    anchor_size = getattr(sampling, "anchor_probe_size", None)
    if anchor_size is not None:
        identity["sampling_anchor_probe_size"] = int(anchor_size)
    n_rethermalize = getattr(sampling, "n_rethermalize", 0)
    if n_rethermalize:
        identity["sampling_n_rethermalize"] = int(n_rethermalize)
    replica_order = getattr(sampling, "replica_order", "cyclic")
    if replica_order != "cyclic":
        identity["sampling_replica_order"] = replica_order
    if hasattr(sampling, "checkpoint_config"):
        identity["sampling_config"] = sampling.checkpoint_config()
    if hasattr(driver.objective, "checkpoint_config"):
        config = driver.objective.checkpoint_config()
        if config:
            identity["objective_config"] = config
    if getattr(driver.objective, "coalesce_tuples", False):
        identity["objective_coalesce_tuples"] = True
    fixed_scales = getattr(sampling, "fixed_component_log_scales", None)
    if fixed_scales is not None:
        identity["sampling_fixed_component_log_scales"] = list(fixed_scales)
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
