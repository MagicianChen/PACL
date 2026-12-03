#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

echo "===== MixSNIPS pretrain ====="
python main.py "${STRUCT[@]}" \
  --task mixsnips --sub_task pretrain \
  --model_dir models/mixsnips_ours \
  --seed 25 --learning_rate 5e-5 --dropout_rate 0.2 \
  --num_train_epochs 3 --train_batch_size 64 --patience 0 \
  --intent_slot_att 0 --slot_loss_coef 2 \
  --do_train --loss_type cosine --loss_form paper \
  --temperature 0.1 --neg_k 10 --pred_threshold 0.5

echo "===== MixSNIPS finetune ====="
python main.py "${STRUCT[@]}" \
  --task mixsnips --sub_task finetune \
  --model_dir models/mixsnips_ours \
  --checkpoint models/mixsnips_ours_pretrain \
  --seed 25 --learning_rate 3e-5 --dropout_rate 0.2 \
  --num_train_epochs 10 --train_batch_size 16 --patience 100 \
  --intent_slot_att 1 --slot_loss_coef 2 --cl_weight 1 \
  --do_train --do_eval --loss_type cosine --loss_form paper \
  --temperature 0.1 --pos_k 5 --neg_k 10 --pred_threshold 0.5
