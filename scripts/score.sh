#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

name="${1:-}"
if [[ -z "$name" ]]; then
  echo "Usage: bash scripts/score.sh {mixatis_ours|mixsnips_ours|mixatis_baseline|mixsnips_baseline}"
  exit 1
fi

case "$name" in
  mixatis_ours)
    task=mixatis; sub=finetune; seed=12; att=1; slot=1; cl=1.5; pos=7; neg=5; tau=0.05; lr=5e-5
    ;;
  mixsnips_ours)
    task=mixsnips; sub=finetune; seed=25; att=1; slot=2; cl=1; pos=5; neg=10; tau=0.1; lr=3e-5
    ;;
  mixatis_baseline)
    task=mixatis; sub=base; seed=12; att=0; slot=2
    ;;
  mixsnips_baseline)
    task=mixsnips; sub=base; seed=25; att=0; slot=2
    ;;
  *)
    echo "Unknown checkpoint: $name"
    exit 1
    ;;
esac

extra=()
if [[ "$sub" == "finetune" ]]; then
  extra+=(--loss_type cosine --loss_form paper --cl_weight "$cl" --pos_k "$pos" --neg_k "$neg" --temperature "$tau" --pred_threshold 0.5 --learning_rate "$lr")
fi

python main.py "${STRUCT[@]}" "${extra[@]}" \
  --task "$task" --sub_task "$sub" \
  --model_dir "checkpoints/${name}" \
  --seed "$seed" --dropout_rate 0.2 --patience 0 \
  --intent_slot_att "$att" --slot_loss_coef "$slot" \
  --do_eval
