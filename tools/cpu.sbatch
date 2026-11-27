#!/usr/bin/env bash
#SBATCH --job-name=nqs-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1
source tools/scratch.sh
printf 'job=%s partition=%s node=%s threads=%s source=%s\n' "$SLURM_JOB_ID" \
    "$SLURM_JOB_PARTITION" "$SLURM_JOB_NODELIST" "$OMP_NUM_THREADS" \
    "$(git rev-parse --verify HEAD 2>/dev/null || echo unborn)"
git status --short
sha256sum uv.lock
if [[ -f benchmarks/uv.lock ]]; then
    sha256sum benchmarks/uv.lock
fi
exec srun "$@"
