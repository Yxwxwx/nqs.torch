#!/usr/bin/env bash
#SBATCH --job-name=nqs-torch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail

# Submit from the repository root. Pass GPU/CPU/memory/time requests to sbatch.
# Example payloads: 1 tools/check_env.py | 2 tools/check_env.py | 1 -m pytest -q
usage() {
    echo "usage: sbatch [Slurm options] slurm/run.sbatch {1|2} {script.py|-m module} [args...]" >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
ranks=$1
shift
[[ $ranks == 1 || $ranks == 2 ]] || usage
if [[ $1 == -m ]]; then
    [[ $# -ge 2 && -n $2 ]] || usage
fi
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${SLURM_SUBMIT_DIR:?Missing Slurm submission directory}"
cd -- "$SLURM_SUBMIT_DIR"
source slurm/scratch.sh
python="$PWD/.venv/bin/python"
[[ -x $python ]] || { echo "Create the locked .venv in the repository first." >&2; exit 1; }
if [[ ${SLURM_JOB_NUM_NODES:-1} != 1 || ${SLURM_NTASKS:-1} != 1 ]]; then
    echo "Request --nodes=1 --ntasks=1; torchrun starts the local GPU ranks." >&2
    exit 1
fi
cpus=${SLURM_CPUS_PER_TASK:-1}
if [[ ! $cpus =~ ^[1-9][0-9]*$ ]] || (( cpus < ranks )); then
    echo "Request at least one CPU per GPU worker with --cpus-per-task." >&2
    exit 1
fi
export OMP_NUM_THREADS=$(( cpus / ranks ))
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export NQS_EXPECTED_RANKS=$ranks PYTHONUNBUFFERED=1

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
if [[ $ranks == 2 ]]; then
    command+=(-m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2)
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

# Validate visibility in the same Slurm step and process environment as the payload.
# Keep scheduler-local ordinals and GPU ownership intact.
exec srun --nodes=1 --ntasks=1 --cpus-per-task="$cpus" \
    bash -c 'set -eu; "$1" tools/check_env.py --visibility-only; shift; exec "$@"' \
    nqs-step "$python" "${command[@]}"
