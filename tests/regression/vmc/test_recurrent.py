"""Check amplitudes, incremental branches and transform derivatives independently."""

import pytest
import torch
from torch import nn

from nqs_torch.hilbert import Q, Space
from nqs_torch.models import MPSRNN, RNN, Autoregressive, Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.wavefunction import RecurrentKernel, prepare_recurrent


def check_model(model, device):
    space = model.space
    x = space.index.unrank(torch.arange(space.index.dimension, device=device))
    values = model(x)
    torch.testing.assert_close(
        (2 * values.real).logsumexp(0), values.real.new_zeros(()), atol=2e-12, rtol=0
    )
    for method in ("iid", "tree"):
        for cache in ("auto", "none"):
            sampler = AutoregressiveSampler(
                space, method=method, cache=cache, validate=True, chunk_size=13
            )
            batch, _ = sampler.sample(
                model, n_samples=53, generator=torch.Generator(device=device).manual_seed(102)
            )
            assert sampler.diagnostics["cache_bytes"] > 0 or cache == "none"
            torch.testing.assert_close(batch.log_psi, model(batch.configurations))
    torch.testing.assert_close(torch.vmap(lambda row: model(row[None])[0])(x), values)
    params = dict(model.named_parameters())

    def f(p):
        out = torch.func.functional_call(model, p, (x,))
        return out.real.sum() + out.imag.sum()

    tangent = {k: torch.randn_like(v) for k, v in params.items()}
    jv = torch.func.jvp(f, (params,), (tangent,))[1]
    grad = torch.autograd.grad(values.real.sum() + values.imag.sum(), tuple(params.values()))
    torch.testing.assert_close(
        jv,
        sum((g * t).sum() for g, t in zip(grad, tangent.values(), strict=True)),
        atol=2e-8,
        rtol=2e-9,
    )


def charge_space():
    q = [Q(i, groups=("U1",)) for i in range(3)]
    return Space([q, q[:2], q, q[:2], q[:2]], sector={0: 3})


def test_gru_sector_and_registered_cell():
    torch.manual_seed(23)
    space = charge_space()
    model = RNN(space, hidden_size=8)
    check_model(model, "cpu")
    x = space.index.unrank(torch.arange(space.index.dimension))
    decoder = model.amplitude_model
    token = torch.nn.functional.pad(x[:, :-1], (1, 0), value=max(space.dims))
    hidden, _ = decoder.cell(decoder.tokens(token))
    phase = torch.nn.functional.linear(
        hidden, decoder.head.weight[3:], decoder.head.bias[3:]
    ).gather(-1, x[..., None])
    expected = torch.pi * (phase / (1 + phase.abs())).sum((1, 2))
    torch.testing.assert_close(model(x).imag, expected)

    class CustomPhase(nn.Module):
        def forward(self, x):
            return x.double().mean(1)

    custom = RNN(space, phase_model=CustomPhase())
    torch.testing.assert_close(custom(x).imag, x.double().mean(1))

    check_cell("cpu")


def check_cell(device):
    space = charge_space()
    labels = torch.arange(3, device=device)

    class Decoder(nn.Module):
        def forward(self, tokens):
            return tokens.double().cumsum(1)[..., None] * labels

    @prepare_recurrent.register(Decoder)
    def kernel(model):
        def step(token, state, *, site):
            total = token + (state[0] if state else 0)
            scores = total.double()[:, None] * labels
            return torch.complex(scores, -scores).conj().imag, (total,)

        return RecurrentKernel(step, 8, 128)

    model = Autoregressive(space, Decoder())
    sampler = AutoregressiveSampler(space, method="tree", validate=True)
    sampler.sample(model, n_samples=60, generator=torch.Generator(device=device).manual_seed(29))
    assert sampler.diagnostics["cache_bytes"] > 0


def check_chain(device):
    qtn = pytest.importorskip("quimb.tensor")
    space = Space([(Q(), Q())] * 5)
    x = space.index.unrank(torch.arange(32, device=device))
    mps = qtn.MPS_rand_state(5, 3, dtype="complex128", seed=128)
    model = MPSRNN(space, mps, edges=((0, 2), (0, 4), (1, 4)), device=device)
    ref = torch.as_tensor(mps.to_dense().reshape(-1), device=device)
    torch.testing.assert_close(model(x).exp(), ref / ref.norm())
    check_model(model, device)
    scaled = mps.copy()
    scaled[0].modify(data=scaled[0].data * 1e150)
    shifted = MPSRNN(space, scaled, edges=((0, 2), (0, 4), (1, 4)), device=device)
    torch.testing.assert_close(shifted(x).exp(), model(x).exp())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    check_model(model, device)


def test_graph_rnn_canonical_gauge_and_nodes():
    check_chain("cpu")
    qtn = pytest.importorskip("quimb.tensor")
    space = Space([(Q(), Q())] * 3)
    seed = qtn.MPS_computational_state("010")
    model = MPSRNN(space, seed)
    logs = model(torch.tensor([[0, 1, 0], [1, 1, 0], [0, 0, 0]]))
    torch.testing.assert_close(logs.exp().real, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))

    torch.manual_seed(53)
    opened = MPSRNN(space, seed, init_noise=0.01)
    x = space.index.unrank(torch.arange(8))
    assert torch.isfinite(opened(x)).all()
    assert opened(x)[2].real.exp().item() > 0.99
    check_model(opened, "cpu")
    with pytest.raises(ValueError, match="init_noise"):
        MPSRNN(space, seed, init_noise=-1)


@pytest.mark.gpu
def test_recurrent_cuda():
    check_model(RNN(charge_space(), hidden_size=16, device="cuda"), "cuda")
    check_cell("cuda")

    class ViewRNN(RNN):
        def conditional_log_probs(self, prefix, *, site):
            logs = super().conditional_log_probs(prefix, site=site)
            return torch.complex(logs, -logs).conj().imag

    space = Space([(Q(), Q())] * 4)
    model = ViewRNN(space, hidden_size=8, device="cuda")
    for method in ("iid", "tree"):
        sampler = AutoregressiveSampler(space, method=method, validate=True)
        sampler.sample(model, n_samples=37, generator=torch.Generator("cuda").manual_seed(27))
    check_chain("cuda")


def test_optimized_decoders_respect_user_overrides():
    space = charge_space()

    def prepare(model: Autoregressive):
        return model.prepare_autoregressive(
            space=space, device=torch.device("cpu"), cache="auto", memory_budget_bytes=1 << 20
        )

    class CustomRNN(RNN):
        def conditional_log_probs(self, prefix, *, site):
            return super().conditional_log_probs(prefix, site=site).flip(-1)

    def add_phase(module, args, logs: torch.Tensor):
        return logs + 0.125j

    assert prepare(CustomRNN(space)) is None
    for model in (RNN(space), Transformer(space, n_layers=1, neighbor_cache_bytes=1 << 20)):
        with model.amplitude_model.tokens.register_forward_hook(lambda *args: None):
            assert prepare(model) is None
            if isinstance(model, Transformer):
                x = space.index.unrank(torch.arange(3))
                assert model.prepare_neighbors(x, n_neighbors=10) is None
        with model.register_forward_hook(add_phase):
            batch, _ = AutoregressiveSampler(space, validate=True).sample(
                model, n_samples=7, generator=torch.Generator().manual_seed(42)
            )
            torch.testing.assert_close(batch.log_psi, model(batch.configurations))
        with pytest.raises(ValueError, match="phase_model resides"):
            type(model)(space, phase_model=nn.Linear(2, 1, device="meta"))
