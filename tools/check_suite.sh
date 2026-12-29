#!/usr/bin/env bash
# Run from a checkout with the locked environment. Select partitions via SBATCH_*.
set -euo pipefail

python=${NQS_PYTHON:-"$PWD/.venv/bin/python"}
[[ -x $python && -r uv.lock ]] || { echo "Run from the prepared checkout." >&2; exit 2; }
[[ $# == 1 ]] || { echo "usage: bash tools/check_suite.sh static|unit|cpu|gpu|gpu-native" >&2; exit 2; }
if [[ $1 == static ]]; then
    uv lock --check
    "${python%/*}/ruff" check
    "${python%/*}/ruff" format --check
    pyright --pythonpath "$python"
    export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
    exec pyright --pythonpath "$python" --verifytypes nqs_torch --ignoreexternal
fi

submit() {
    local name=$1
    shift
    echo "Submitting $name. See logs/$name-<job>.out and .err." >&2
    sbatch --wait --job-name="$name" --time="${SBATCH_TIMELIMIT:-00:30:00}" "$@"
}

tests=(-m pytest -q -rs --tb=short -p no:cacheprovider)
mkdir -p logs
case $1 in
    unit|cpu)
        export CUDA_VISIBLE_DEVICES='' NQS_TEST_DIST_DEVICE=cpu
        if [[ $1 == unit ]]; then
            submit nqs-unit --cpus-per-task=4 tools/cpu.sbatch "$python" "${tests[@]}"
            exit 0
        fi
        submit nqs-cpu --cpus-per-task=4 tools/cpu.sbatch "$python" "${tests[@]}" tests -m 'not gpu and not distributed'
        submit nqs-gloo --cpus-per-task=16 tools/cpu.sbatch "$python" \
            -m torch.distributed.run --standalone --nproc-per-node=4 --no-python \
            /usr/bin/env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
            "$python" "${tests[@]}" tests -m 'distributed and not gpu'
        ;;
    gpu|gpu-native)
        export NQS_TEST_DIST_DEVICE=cuda
        native=()
        if [[ $1 == gpu-native ]]; then native=(--require-native); fi
        run=(--cpus-per-task=8 --gres=gpu:2 tools/run.sbatch 2)
        submit nqs-cuda "${run[@]}" tools/check_env.py --pytest "${native[@]}"
        submit nqs-nccl "${run[@]}" "${tests[@]}" tests -m distributed
        ;;
    *) echo "Unknown suite: $1" >&2; exit 2 ;;
esac
