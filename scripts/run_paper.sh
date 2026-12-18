#!/usr/bin/env bash
# Run the paper's LIBERO-PRO swap evaluation: every task group of paper_groups.txt as its own process.
#   CKPT=<pi05_libero_pytorch> OUT=runs/contrastflow OMEGA=2 bash scripts/run_paper.sh
# Groups run sequentially. For multiple GPUs, run different lines on different GPUs using CUDA_VISIBLE_DEVICES.
# Optional: MASKS=<dir with register_masks_<suite>.pt> (default: register_masks/ of this repo),
#           DATA=<folder with bddl_files/ and init_files/> (default: third_party/liberopro_swap/).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${CKPT:?set CKPT}" "${OUT:?set OUT}"
OMEGA="${OMEGA:-2.0}"
MASKS="${MASKS:-$HERE/../register_masks}"
grep -v '^#' "$HERE/paper_groups.txt" | while read -r suite tasks; do
  [[ -z "${suite:-}" ]] && continue
  python "$HERE/eval_liberopro.py" --suite "$suite" --task_ids "$tasks" --omega "$OMEGA" \
    --checkpoint "$CKPT" --register_cache "$MASKS/register_masks_${suite}.pt" \
    ${DATA:+--liberopro_data "$DATA"} --out_dir "$OUT" < /dev/null
done
