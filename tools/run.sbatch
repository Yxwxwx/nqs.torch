#!/usr/bin/env bash
#SBATCH --job-name=nqs-torch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail

# Run from the repository root via sbatch or as the single task of an srun step.
# Example payload: 4 tools/check_env.py --pytest
usage() {
    echo "usage: bash tools/run.sbatch {1|2|3|4} {script.py|-m module} [args...] (inside Slurm)" >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
ranks=$1
shift
[[ $ranks =~ ^[1-4]$ ]] || usage
if [[ $1 == -m ]]; then
    [[ $# -ge 2 && -n $2 ]] || usage
fi
: "${SLURM_JOB_ID:?Launch this script with Slurm}"
: "${SLURM_SUBMIT_DIR:?Missing Slurm submission directory}"
cd -- "$SLURM_SUBMIT_DIR"
source tools/scratch.sh
python="${NQS_PYTHON:-"$PWD/.venv/bin/python"}"
[[ -x $python ]] || { echo "Set NQS_PYTHON to a prepared interpreter or create .venv." >&2; exit 1; }
if [[ ${SLURM_JOB_NUM_NODES:-1} != 1 || ${SLURM_NTASKS:-1} != 1 ]]; then
    echo "Request --nodes=1 --ntasks=1; torchrun starts the local GPU ranks." >&2
    exit 1
fi
cpus=${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-1}}
if [[ ! $cpus =~ ^[1-9][0-9]*$ ]] || (( cpus < ranks )); then
    echo "The Slurm allocation must provide at least one CPU per GPU worker." >&2
    exit 1
fi
threads=${NQS_THREADS_PER_WORKER:-$(( cpus / ranks ))}
if [[ ! $threads =~ ^[1-9][0-9]*$ ]] || (( threads > cpus / ranks )); then
    echo "NQS_THREADS_PER_WORKER must fit the CPU allocation divided among workers." >&2
    exit 1
fi
export OMP_NUM_THREADS=$threads
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export NQS_EXPECTED_RANKS=$ranks PYTHONUNBUFFERED=1
if [[ ${SLURM_STEP_ID:-batch} == batch ]]; then
    export NQS_JOB_GPU_COUNT="${SLURM_GPUS_ON_NODE:-}"
fi

source_rev=unrecorded
source_state=unknown
if command -v git >/dev/null && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    source_rev=$(git rev-parse --verify HEAD 2>/dev/null || echo unborn)
    if changes=$(git status --porcelain --untracked-files=normal); then
        source_state=clean
        [[ -z $changes ]] || source_state=dirty
    fi
fi

command=("$python")
if (( ranks > 1 )); then
    command+=(-m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$ranks")
    if [[ $1 == -m ]]; then
        shift
        command+=(--module)
    fi
fi
command+=("$@")
printf 'job=%s partition=%s node=%s cpus=%s threads/worker=%s source=%s tree=%s\n' \
    "$SLURM_JOB_ID" "${SLURM_JOB_PARTITION:-unknown}" "${SLURM_JOB_NODELIST:-unknown}" \
    "$cpus" "$OMP_NUM_THREADS" "$source_rev" "$source_state"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u || true
fi
sha256sum uv.lock
printf 'launch:'
printf ' %q' "${command[@]}"
printf '\n'

# sbatch starts in the batch step. A payload launched by srun is already in its step.
step=()
if [[ ${SLURM_STEP_ID:-batch} == batch ]]; then
    step=(srun --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=cores)
fi
exec "${step[@]}" bash -c 'set -eu; "$1" tools/check_env.py --visibility-only; shift; exec "$@"' \
    nqs-step "$python" "${command[@]}"
