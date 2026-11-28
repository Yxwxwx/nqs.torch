# Sourced inside an allocation before Python starts.
scratch=
for candidate in "${SLURM_TMPDIR:-}" "/nvme/$USER" /nvme; do
    [[ -d $candidate && -w $candidate ]] || continue
    findmnt -n -o SOURCE -T "$candidate" | awk '/nvme/{ok=1} END{exit !ok}' || continue
    scratch=$(mktemp -d "$candidate/nqs-${SLURM_JOB_ID}-XXXXXX")
    break
done
if [[ -z $scratch ]]; then
    mkdir -p "logs/scratch/$SLURM_JOB_ID"
    scratch=$(mktemp -d "$PWD/logs/scratch/$SLURM_JOB_ID/run-XXXXXX")
fi
df -h "$scratch"
export TMPDIR=$scratch PYSCF_TMPDIR=$scratch TRITON_CACHE_DIR="$scratch/triton"
export TORCHINDUCTOR_CACHE_DIR="$scratch/torchinductor"
printf 'scratch=%s\n' "$scratch"
