#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

echo "===== MixATIS pretrain ====="
python main.py "${STRUCT[@]}" \
  --task mixatis --sub_task pretrain \
  --model_dir models/mixatis_ours \
  --seed 12 --learning_rate 5e-5 --dropout_rate 0.2 \
  --num_train_epochs 1 --train_batch_size 32 --patience 0 \
  --intent_slot_att 0 --slot_loss_coef 2 \
  --do_train --loss_type cosine --loss_form paper \
  --temperature 0.1 --neg_k 10 --pred_threshold 0.5

echo "===== MixATIS finetune ====="
python main.py "${STRUCT[@]}" \
  --task mixatis --sub_task finetune \
  --model_dir models/mixatis_ours \
  --checkpoint models/mixatis_ours_pretrain \
  --seed 12 --learning_rate 5e-5 --dropout_rate 0.2 \
  --num_train_epochs 10 --train_batch_size 16 --patience 0 \
  --intent_slot_att 1 --slot_loss_coef 1 --cl_weight 1.5 \
  --do_train --do_eval --loss_type cosine --loss_form paper \
  --temperature 0.05 --pos_k 7 --neg_k 5 --pred_threshold 0.5
