# Sourced by the scripts in this folder: run from the repository root with the repo on PYTHONPATH, and map a policy
# name to its config and checkpoint. released = the SimToolReal policy (python download_pretrained_policy.py);
# v1 ... v5 = our velocity-goal policies (python download_velocity_policies.py); v5 is the final model of the report.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

policy_files() {  # policy_files <name>: sets CONFIG and CKPT, or exits with a hint
    case "$1" in
        released) CONFIG=pretrained_policy/config.yaml; CKPT=pretrained_policy/model.pth
                  HINT="python download_pretrained_policy.py" ;;
        v[1-5])   CONFIG=velocity_policies/velocity_$1/config.yaml; CKPT=velocity_policies/velocity_$1/model.pth
                  HINT="python download_velocity_policies.py --versions ${1#v}" ;;
        *) echo "unknown policy '$1' (released, v1 ... v5)"; exit 1 ;;
    esac
    for f in "$CONFIG" "$CKPT"; do
        [ -f "$f" ] || { echo "missing $f: download it first with: $HINT"; exit 1; }
    done
}
