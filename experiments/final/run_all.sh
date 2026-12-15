#!/usr/bin/env bash
# Final-report experiments, start to finish, on one GPU machine (tested for an NVIDIA L4).
#
#   bash experiments/final/run_all.sh            # every stage in order
#   bash experiments/final/run_all.sh sft dpo    # only the named stages
#
# Stages (each one only needs the ones before it to have run once):
#   setup     install the package
#   data      pipeline (downloads ~4 GB, ~45 min, CPU), ParaDeHate pairs, SFT files, eval set
#   sft       stage 1 on ParaDeHate (shared), stage 2 plain / control tokens / no ParaDeHate
#   dpo       sample 8 per input from the control-token and the plain model, score, DPO on each
#             (the 2x2 ablation: control tokens x DPO), rerank the eval set (best of 8, no DPO)
#   predict   greedy rewrites of the eval sections by every adapter
#   baselines the committed baseline outputs (mute, dictionary, BART-detox, untuned 1.5B,
#             prompted 7B, free v2, reverse context), rebuilt from baselines/*.patch.jsonl
#   evaluate  scores, error tags, human-ranking sheet
#
# Run it inside tmux or screen so a dropped SSH connection does not stop it:
#   tmux new -s rr     (detach: Ctrl-b d, back: tmux attach -t rr)
# Everything is logged to outputs/final_logs/<stage>.log.

set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p outputs/final_logs
STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(setup data baselines sft dpo predict evaluate)

T="python -m radio_ready.train"
D="python -m radio_ready.dpo"
BASE="${BASE:-Qwen/Qwen2.5-1.5B-Instruct}"   # override only for a smoke test
SFT_ARGS="--batch-size 1 --grad-accum 2 --max-len 512 --eval-every 50"

run() {  # run <stage> <command...>: print, log, stop on failure
  echo ">>> $*" | tee -a "outputs/final_logs/$STAGE.log"
  "$@" 2>&1 | tee -a "outputs/final_logs/$STAGE.log"
}

for STAGE in "${STAGES[@]}"; do
  echo "===== $STAGE ($(date)) ====="
  case "$STAGE" in
  setup)
    run pip install -r requirements.txt
    run pip install -e .
    run python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
    ;;
  data)
    run python -m radio_ready.pipeline
    run python -m radio_ready.download paradehate
    run python -m radio_ready.paradehate
    run python -m radio_ready.sft --name sft_plain
    run python -m radio_ready.sft --controls edit syl rhyme --name sft_edit_syl_rhyme
    run python -m radio_ready.eval_set
    ;;
  sft)
    # one full epoch of ParaDeHate (no control tokens on it), shared by every stage 2 run
    run $T train --data sft_plain --sources paradehate --name stage1 --base "$BASE" $SFT_ARGS
    run $T train --data sft_plain --sources genius kidzbop --resume stage1 --name plain_stage2 --epochs 3 $SFT_ARGS
    run $T train --data sft_edit_syl_rhyme --sources genius kidzbop --resume stage1 --name ctrl_stage2 --epochs 3 $SFT_ARGS
    # ablation: control tokens, lyric pairs only (no ParaDeHate stage)
    run $T train --data sft_edit_syl_rhyme --sources genius kidzbop --name ctrl_no_paradehate --base "$BASE" --epochs 3 $SFT_ARGS
    ;;
  dpo)
    run $D sample --adapter ctrl_stage2 --samples 8
    run $D score --adapter ctrl_stage2
    run $D train --adapter ctrl_stage2 --name ctrl_dpo
    run $D sample --adapter plain_stage2 --samples 8
    run $D score --adapter plain_stage2
    run $D train --adapter plain_stage2 --name plain_dpo
    # best-of-8 by the same reward on the eval sections, no DPO (the reranking ablation)
    run $D sample --adapter ctrl_stage2 --input eval --samples 8
    run $D score --adapter ctrl_stage2 --input eval
    run $D rerank --adapter ctrl_stage2
    ;;
  predict)
    for A in plain_stage2 ctrl_stage2 ctrl_no_paradehate ctrl_dpo plain_dpo; do
      run $T predict --adapter "$A"
    done
    ;;
  baselines)
    run python -m radio_ready.baselines --rebuild || echo "!!! baseline rebuild failed, continuing"
    ;;
  evaluate)
    run python -m radio_ready.evaluate --group test
    run python -m radio_ready.errors eval_sections_test
    run python -m radio_ready.human_eval sheet --sections 30 --systems \
      sft-plain_stage2_eval_sections sft-ctrl_stage2_eval_sections \
      sft-ctrl_dpo_eval_sections baseline-free-v2_eval_sections
    ;;
  *) echo "unknown stage: $STAGE"; exit 1 ;;
  esac
done
echo "done: results in outputs/evaluation/eval_sections_test/ and outputs/human_eval/ranking/"
