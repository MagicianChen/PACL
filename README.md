# PACL: Prediction-Aware Contrastive Learning for Multi-Intent NLU

[中文说明](README.zh-CN.md)

Code for [A Two-Stage Prediction-Aware Contrastive Learning Framework for Multi-Intent NLU](https://aclanthology.org/2024.lrec-main.157/) (Chen, Yao, Wong, and Chao, LREC-COLING 2024). [[arXiv]](https://arxiv.org/abs/2405.02925)

Multi-intent NLU takes one utterance and predicts every intent in it, together with a slot label for each token. Contrastive methods usually freeze each other utterance as either a positive or a negative. That misses intents that two utterances share: they can match on one intent and differ on another.

PACL uses that overlap in two stages.

1. **Word-level pre-training.** Intent-bearing words (mostly nouns and adjectives) are taken out of the original utterances and paired with the intents they indicate. The model is trained on this word-level set with intent classification and a standard contrastive loss, so it learns which words point to which intents before it sees a full sentence. This stage does not use sentence structure. The loss is intent classification plus contrastive learning.

2. **Prediction-aware contrastive fine-tuning.** The pretrained model is then trained on the original utterances for intent detection and slot filling. Another sample is not a fixed positive or negative. If the anchor still misses an intent, samples that contain that intent are pulled closer. If the anchor already predicts an intent correctly, samples that only repeat that intent are pushed away. Samples with the same intent label stay positive, and samples with no intent in common stay negative. An intent–slot attention layer ties the two tasks together during this stage.

![Overview of PACL. The top row is word-level pre-training. The bottom row is prediction-aware contrastive fine-tuning: solid arrows are positive samples and dashed arrows are negative samples.](figures/overview.png)

## Results

Scores are Intent accuracy / Slot F1 / Overall accuracy on the test set.

| Dataset | Model | Intent | Slot F1 | Overall |
|---|---|---:|---:|---:|
| MixATIS | SLIM baseline | 78.9 | 86.1 | 45.9 |
| MixATIS | PACL | 82.7 | 86.2 | 50.1 |
| MixSNIPS | SLIM baseline | 95.8 | 96.3 | 83.4 |
| MixSNIPS | PACL | 96.6 | 96.7 | 84.9 |

The SLIM baseline is the joint BERT model without the two-stage contrastive training. The PACL rows are the fine-tuned checkpoints in this repository.

## Data

Pre-training and fine-tuning use different files.

```
data/pretrain/{mixatis,mixsnips}/{train,dev,test}    # word-level, stage 1
data/finetune/{mixatis,mixsnips}/{train,dev,test}    # utterance-level, stage 2 and scoring
```

Fine-tuning reads `slot_probs.json` from the fine-tuning train split.

## Checkpoints

`main.py` appends the sub-task name to `--model_dir`, so a directory ends in `_finetune` or `_base`.

| Script name | Directory | Checkpoint |
|---|---|---|
| `mixatis_ours` | `checkpoints/mixatis_ours_finetune` | MixATIS PACL fine-tuning checkpoint, last epoch (`patience 0`) |
| `mixsnips_ours` | `checkpoints/mixsnips_ours_finetune` | MixSNIPS PACL fine-tuning checkpoint (`patience 100`) |
| `mixatis_baseline` | `checkpoints/mixatis_baseline_base` | MixATIS SLIM baseline, last epoch |
| `mixsnips_baseline` | `checkpoints/mixsnips_baseline_base` | MixSNIPS SLIM baseline, last epoch |

## Setup

```bash
pip install -r requirements.txt
```

Place `bert-base-uncased` at `./bert-base-uncased` (`config.json`, `vocab.txt`, and `pytorch_model.bin`). Training and scoring both load the tokenizer from there.

## Score

```bash
bash scripts/score.sh mixatis_ours
bash scripts/score.sh mixsnips_ours
bash scripts/score.sh mixatis_baseline
bash scripts/score.sh mixsnips_baseline
```

Intent, slot, and overall accuracy are printed and written under `logs/`.

## Train

```bash
bash scripts/train_mixatis.sh
bash scripts/train_mixsnips.sh
```

Each script runs word-level pre-training, then prediction-aware fine-tuning. New checkpoints go to `models/` and do not overwrite `checkpoints/`.

### MixATIS

Pre-training: 1 epoch, batch size 32, learning rate 5e-5, seed 12, slot-loss coefficient 2, temperature 0.1, 10 negatives.

Fine-tuning: 10 epochs, batch size 16, learning rate 5e-5, seed 12, patience 0, slot loss : contrastive loss = 1 : 1.5, temperature 0.05, 7 positives, 5 negatives, threshold 0.5, `intent_slot_att=1`.

### MixSNIPS

Pre-training: 3 epochs, batch size 64, learning rate 5e-5, seed 25, slot-loss coefficient 2, temperature 0.1, 10 negatives.

Fine-tuning: 10 epochs, batch size 16, learning rate 3e-5, seed 25, patience 100, slot loss : contrastive loss = 2 : 1, temperature 0.1, 5 positives, 10 negatives, threshold 0.5, `intent_slot_att=1`.

## Citation

```bibtex
@inproceedings{chen-etal-2024-two,
    title = "A Two-Stage Prediction-Aware Contrastive Learning Framework for Multi-Intent {NLU}",
    author = "Chen, Guanhua and Yao, Yutong and Wong, Derek F. and Chao, Lidia S.",
    booktitle = "Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)",
    month = may,
    year = "2024",
    address = "Torino, Italia",
    publisher = "ELRA and ICCL",
    url = "https://aclanthology.org/2024.lrec-main.157/",
    pages = "1778--1788"
}
```
