#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs models

STRUCT=(
  --model_type multibert
  --data_dir ./data/finetune
  --pretrained_data_dir ./data/pretrain
  --multi_intent 1
  --intent_seq 0
  --tag_intent 1
  --BI_tag 1
  --intent_attn 1
  --cls_token_cat 1
  --num_mask 6
  --tag_intent_coef 1
)
