# PACL on MixATIS and MixSNIPS

[中文说明](README.zh-CN.md)

Code to train and score our PACL runs on MixATIS and MixSNIPS, together with the two best checkpoints and the two baseline checkpoints.

Test scores below are Intent accuracy / Slot F1 / Overall accuracy.

| Dataset | Run | Intent | Slot F1 | Overall |
|---|---|---:|---:|---:|
| MixATIS | Baseline | 78.9 | 86.1 | 45.9 |
| MixATIS | Ours | **82.7** | **86.2** | **50.1** |
| MixSNIPS | Baseline | 95.8 | 96.3 | 83.4 |
| MixSNIPS | Ours | **96.6** | **96.7** | **84.9** |

## Checkpoints

| Name | Path | What it is |
|---|---|---|
| `mixatis_ours` | `checkpoints/mixatis_ours_finetune` | Best MixATIS model |
| `mixsnips_ours` | `checkpoints/mixsnips_ours_finetune` | Best MixSNIPS model |
| `mixatis_baseline` | `checkpoints/mixatis_baseline_base` | MixATIS baseline, last epoch |
| `mixsnips_baseline` | `checkpoints/mixsnips_baseline_base` | MixSNIPS baseline, last epoch |

`main.py` appends the sub-task name to `--model_dir`, so the directory on disk ends with `_finetune` or `_base`.

## Setup

```bash
pip install -r requirements.txt
```

Download `bert-base-uncased` into `./bert-base-uncased` (config, vocab, and `pytorch_model.bin`). Training and scoring both load the tokenizer and BERT initialization from that directory.

## Score the released checkpoints

```bash
bash scripts/score.sh mixatis_ours
bash scripts/score.sh mixsnips_ours
bash scripts/score.sh mixatis_baseline
bash scripts/score.sh mixsnips_baseline
```

Intent, slot, and overall accuracy are printed and also written under `logs/`.

## Train the two best settings

```bash
bash scripts/train_mixatis.sh
bash scripts/train_mixsnips.sh
```

New checkpoints are written to `models/`, not over the released files in `checkpoints/`.

### MixATIS

Pretrain: 1 epoch, batch 32, learning rate 5e-5, seed 12, slot loss 2, temperature 0.1, 10 negatives.

Finetune: 10 epochs, batch 16, learning rate 5e-5, seed 12, patience 0 (the saved model is the last epoch), slot:contrastive = 1:1.5, temperature 0.05, 7 positives, 5 negatives, threshold 0.5. `intent_slot_att=1`.

### MixSNIPS

Pretrain: 3 epochs, batch 64, learning rate 5e-5, seed 25, slot loss 2, temperature 0.1, 10 negatives.

Finetune: 10 epochs, batch 16, learning rate 3e-5, seed 25, patience 100 (the file is the best dev checkpoint), slot:contrastive = 2:1, temperature 0.1, 5 positives, 10 negatives, threshold 0.5. `intent_slot_att=1`.
