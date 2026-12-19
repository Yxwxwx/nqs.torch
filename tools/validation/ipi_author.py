"""Read the verified author's code in the isolated JAX environment. No package imports."""

import hashlib
import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np

p = Path("plan/ipi-phase0")
out = Path(os.environ["IPI_RUN"])
sys.path[:0] = [str(p / "probes"), str(p / "refs/nqs-adiabatic")]
replay = import_module("replay_author")
jax = import_module("jax")
jnp = import_module("jax.numpy")
lx = import_module("lineax")
jacobian = import_module("atr.jacobian").jacobian
transport = import_module("atr.transport")
ResidualRBM = import_module("atr.models").ResidualRBM
model_params = import_module("atr.models.utils").model_params
SoftSpectralSolver = import_module("atr.linalg").SoftSpectralSolver
assert jax.config.x64_enabled


def values(x):
    return [np.asarray(v) for v in jax.tree.leaves(model_params(x))]


def flatten(x):
    return np.concatenate([a.ravel() for a in values(x)])


def init():
    assert (
        hashlib.sha256(replay.nb.read_bytes()).hexdigest()
        == "709cea294d9e1ef4afb97105824e9de8a6fe8ccc80ae0382b1821404e56346a2"
    )
    cells = [c for c in json.loads(replay.nb.read_bytes())["cells"] if c["cell_type"] == "code"]
    env: dict = {"__name__": "__main__"}
    for i in range(8):
        exec(compile("".join(cells[i]["source"]), str(replay.nb) + f"#{i}", "exec"), env)
    return env


def fixture():
    env = init()
    model = env["logpsi"]
    x = env["sampler"](model, jax.random.PRNGKey(711)).reshape(-1, 10)[:32]
    h = env["H0"] + 0.15 * env["V"]
    shift = -8.31
    for name, v in jax.tree_util.tree_flatten_with_path(model_params(model))[0]:
        print(jax.tree_util.keystr(name), v.shape, v.dtype)
    np.savez(out / "R1-init.npz", *values(model), anchor=np.array(env["spectrum"].unitary[0]))
    for i in range(6):
        key = jax.random.fold_in(jax.random.PRNGKey(42), i)
        key1, key2 = jax.random.split(key)
        net = ResidualRBM((4, 4), n_channels=8, n_blocks=2, kernel_size=3, key=key2)
        np.savez(
            out / f"R2-{i + 1:02d}-init.npz",
            *values(net),
            np.ones(2),
            key=np.asarray(key),
            sampler=np.asarray(key1),
        )

    @jax.jit
    def action(samples):
        opts = dict(chunk_size=8)
        d = transport.inverse_power_update(
            model, samples, h, shift, solver=SoftSpectralSolver(rcond=1e-5, acond=1e-7), **opts
        )
        t = lx.materialise(jacobian(model, samples, centered=True, **opts)).as_matrix()
        b = lx.materialise(
            transport.projected_jacobian(model, samples, h, shift, **opts)
        ).as_matrix()
        return d, t, b

    d, t, b = action(x)
    np.savez(
        out / "real_rbm.npz",
        dx=flatten(d),
        X=np.asarray(t) / np.sqrt(len(x)),
        Y=np.asarray(b) / np.sqrt(len(x)),
        log=np.asarray(jax.vmap(model)(x)),
        x=np.asarray(x),
        omega=shift,
        lam=0.15,
    )
    print("stored", len(flatten(d)))


def square_fixture():
    # A second check on all axes of the paper geometry, including the Fourier head.
    x = np.random.default_rng(414).choice(np.array([-1.0, 1.0]), (24, 4, 4))
    outputs = []
    for i in range(6):
        key = jax.random.fold_in(jax.random.PRNGKey(42), i)
        net = ResidualRBM(
            (4, 4), n_channels=8, n_blocks=2, kernel_size=3, key=jax.random.split(key)[1]
        )
        outputs.append(np.asarray(jax.vmap(net)(jnp.asarray(x))))
    np.savez(out / "square_rbm.npz", x=x, logs=np.stack(outputs))


def train():
    start = time.perf_counter()
    directory = out / "R1-01"
    directory.mkdir()

    def capture(cell, env):
        exec(cell, env)
        if cell.co_filename.endswith("#14"):
            original = env["inverse_power_iter"]
            stage = 0

            def invoke(model, h, shift, t, key):
                nonlocal stage
                if int(t) == 1:
                    stage += 1
                before = flatten(model)
                updated, obs = original(model, h, shift, t, key)
                arr = flatten(updated)
                rec = {
                    "run_id": "R1-01",
                    "job": os.environ["SLURM_JOB_ID"],
                    "segment": stage,
                    "attempt": int(t),
                    "seed": 42,
                    "key": np.asarray(key).tolist(),
                    "energy": float(obs[0]),
                    "variance": float(obs[1]),
                    "shift": float(shift),
                    "elapsed": time.perf_counter() - start,
                    "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                    "displacement": float(np.linalg.norm(arr - before)),
                }
                with (directory / "steps.jsonl").open("a") as f:
                    print(json.dumps(rec, allow_nan=False), file=f)
                np.save(directory / f"s{stage:02d}.npy", arr)
                return updated, obs

            env["inverse_power_iter"] = invoke

    vars(replay)["exec"] = capture
    env, steps = replay.training()
    payload = dict(
        steps=steps,
        energies=env["energies"],
        variances=env["energy_vars"],
        grid=env["lambda_grid"],
        elapsed=time.perf_counter() - start,
        device=str(jax.devices()[0]),
    )
    (directory / "sealed.json").write_text(json.dumps(payload, default=float, indent=2))


def judge():
    directory = out / "R1-01"
    data = json.loads((directory / "sealed.json").read_text())
    env = init()
    model = env["logpsi"]
    leaves, tree = jax.tree.flatten(model_params(model))

    def restore(i):
        arr = np.load(directory / f"s{i:02d}.npy")
        subs = np.split(arr, np.cumsum([x.size for x in leaves])[:-1])
        return jax.tree.unflatten(
            tree, [jnp.asarray(a.reshape(x.shape)) for x, a in zip(leaves, subs, strict=True)]
        )

    env.update(
        y=[restore(i) for i in range(1, 20)],
        energies=data["energies"],
        energy_vars=data["variances"],
        lambda_grid=data["grid"],
    )
    result = replay.judge(env, data["steps"])
    (out / "author_full.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["points"][-1])


if __name__ == "__main__":
    dict(fixture=fixture, train=train, judge=judge, square=square_fixture)[sys.argv[1]]()
