#!/bin/bash
# Cross-feature variant of run.sh. Identical to the rankmixer baseline
# in run.sh except for the two flags that activate the CrossNSTokenizer.
# Both num_cross_tokens=16 and the default cross_pairs.json (16 pairs) are
# tuned to keep the rank_mixer_mode=full constraint satisfied:
#   T = num_queries*num_sequences + num_ns
#     = 2*4         + (5 + 1 + 2 + 16)
#     = 8           + 24
#     = 32           (divides d_model=64, so full mode stays valid)
#
# Override on the command line works the same as run.sh:
#   bash run_cross.sh --num_cross_tokens 0    # disable cross at runtime
#   bash run_cross.sh --batch_size 512 ...    # any other train.py arg
 
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"
 
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    --num_cross_tokens 16 \
    --cross_pairs_json "${SCRIPT_DIR}/cross_pairs.json" \
    --max_kept_best_ckpts 3 \
    "$@"
 