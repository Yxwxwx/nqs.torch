"""Restore frozen inputs without modifying the caller's owned snapshot."""

import math

import pytest
import torch

from nqs_torch.estimator import LanczosWavefunction
from nqs_torch.models import FrozenState, RefinedWavefunction, SymmetryProjected

from .test_core import single_site
from .test_model_space_refinement import _TableState


def test_freeze_copies_scalar_buffers_and_guards_nested_modules():
    raw = torch.nn.BatchNorm1d(2, dtype=torch.float64)
    first = FrozenState(raw)
    second = FrozenState(first)
    assert isinstance(second.model, FrozenState)
    second.model.verify_immutable()
    assert not second.shares_storage_with(first)
    assert raw.num_batches_tracked is not None
    raw.num_batches_tracked.add_(1)
    first.verify_immutable()
    next(first.buffers()).add_(1)
    with pytest.raises(RuntimeError, match="mutated"):
        FrozenState(first)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("kind", ["refined", "lanczos", "projected"])
def test_deployed_frozen_inputs_keep_their_own_scale_and_storage(kind, device, tmp_path):
    h = single_site(torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64)))
    raw = _TableState(h.space, torch.tensor([2.0, 4.0]))
    template = _TableState(h.space, torch.tensor([5.0, -3.0]))
    for model in (raw, template):
        model.register_buffer("counter", torch.tensor(1))
    frozen = FrozenState(raw, log_scale_offset=math.log(2))
    spec = FrozenState(template, log_scale_offset=-1.0)
    rows = h.space.index.unrank(torch.arange(2, device=device))
    path = tmp_path / "frozen.pt"
    if kind == "refined":
        wf = RefinedWavefunction(
            h.space,
            n_roots=1,
            network=frozen,
            coef_network=torch.ones(1, 1),
            extra_modules=[FrozenState(raw, log_scale_offset=math.log(4))],
            coef_extra=torch.full((1, 1), 2.0),
        )
        wf.save(path)
        refined = RefinedWavefunction.load(
            path,
            h.space,
            network=spec,
            extra_modules=[lambda: FrozenState(raw)],
            device=device,
        )
        loaded = refined.network
        values = refined.amplitude(rows)
        expected = [2.0, 4.0]
    elif kind == "projected":
        SymmetryProjected(frozen, permutations=[[0]], characters=[1.0]).save(path)
        projected = SymmetryProjected.load(path, model=spec, device=device)
        loaded = projected.model
        values = projected.amplitude(rows)
        expected = [1.0, 2.0]
    else:
        LanczosWavefunction(h, frozen, coeffs=[1.0, 0.25], center_c=0.0).save(path)
        lanczos = LanczosWavefunction.load(path, H=h, model=spec, device=device)
        loaded = lanczos.base_model
        values = lanczos.amplitude(rows)
        expected = [1.25, 1.5]
    spec.verify_immutable()
    assert isinstance(loaded, FrozenState)
    assert not loaded.shares_storage_with(spec)
    assert next(loaded.buffers()).device == rows.device
    assert loaded.space is h.space and loaded.log_scale_offset == math.log(2)
    assert spec.log_scale_offset == -1.0
    torch.testing.assert_close(values, values.new_tensor(expected), atol=1e-13, rtol=1e-13)
    next(loaded.parameters()).zero_()
    with pytest.raises(RuntimeError, match="mutated"):
        loaded.verify_immutable()


def test_scale_digest_and_template_fallback_for_legacy_payloads():
    h = single_site(torch.eye(2))
    raw = _TableState(h.space, torch.tensor([1.0, 3.0]))
    model = FrozenState(raw, log_scale_offset=0.75)
    wf = RefinedWavefunction(h.space, n_roots=1, network=model, coef_network=torch.ones(1, 1))
    payload = wf.state_dict_payload()
    payload["frozen_offsets"]["network"] += 0.5
    with pytest.raises(ValueError, match="digest mismatch"):
        RefinedWavefunction.from_state_dict_payload(payload, h.space, network=model)
    model.verify_immutable()
    assert model.log_scale_offset == 0.75
    del payload["frozen_offsets"]
    payload["deploy_digest"] = wf._weights_digest()
    restored = RefinedWavefunction.from_state_dict_payload(payload, h.space, network=model)
    assert restored.deploy_digest() == wf.deploy_digest()
