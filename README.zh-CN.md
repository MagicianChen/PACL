# MixATIS / MixSNIPS 上的 PACL

[English](README.md)

这里只保留我们方法的训练代码、打分代码，以及两个最优 checkpoint 和两个 baseline 的最终 checkpoint。

下表是测试集上的 Intent 准确率 / Slot F1 / Overall 准确率。

| 数据 | 结果 | Intent | Slot F1 | Overall |
|---|---|---:|---:|---:|
| MixATIS | Baseline | 78.9 | 86.1 | 45.9 |
| MixATIS | 我们的方法 | **82.7** | **86.2** | **50.1** |
| MixSNIPS | Baseline | 95.8 | 96.3 | 83.4 |
| MixSNIPS | 我们的方法 | **96.6** | **96.7** | **84.9** |

## Checkpoint

| 名称 | 路径 | 内容 |
|---|---|---|
| `mixatis_ours` | `checkpoints/mixatis_ours_finetune` | MixATIS 最优模型 |
| `mixsnips_ours` | `checkpoints/mixsnips_ours_finetune` | MixSNIPS 最优模型 |
| `mixatis_baseline` | `checkpoints/mixatis_baseline_base` | MixATIS baseline，最后一轮 |
| `mixsnips_baseline` | `checkpoints/mixsnips_baseline_base` | MixSNIPS baseline，最后一轮 |

`main.py` 会把子任务名接到 `--model_dir` 后面，所以磁盘上的目录以 `_finetune` 或 `_base` 结尾。

## 环境

```bash
pip install -r requirements.txt
```

把 `bert-base-uncased` 放到 `./bert-base-uncased`（需要 config、vocab 和 `pytorch_model.bin`）。训练和打分都会从这里读 tokenizer，并用来初始化 BERT。

## 给已发布的 checkpoint 打分

```bash
bash scripts/score.sh mixatis_ours
bash scripts/score.sh mixsnips_ours
bash scripts/score.sh mixatis_baseline
bash scripts/score.sh mixsnips_baseline
```

Intent、Slot、Overall 会打印出来，同时写入 `logs/`。

## 按两个最优配置重新训练

```bash
bash scripts/train_mixatis.sh
bash scripts/train_mixsnips.sh
```

新模型写到 `models/`，不会覆盖 `checkpoints/` 里已发布的权重。

### MixATIS

预训练：1 个 epoch，batch 32，学习率 5e-5，seed 12，slot loss 系数 2，温度 0.1，负样本 10。

微调：10 个 epoch，batch 16，学习率 5e-5，seed 12，patience 0（保存的是最后一轮），slot:对比损失 = 1:1.5，温度 0.05，正样本 7，负样本 5，阈值 0.5。`intent_slot_att=1`。

### MixSNIPS

预训练：3 个 epoch，batch 64，学习率 5e-5，seed 25，slot loss 系数 2，温度 0.1，负样本 10。

微调：10 个 epoch，batch 16，学习率 3e-5，seed 25，patience 100（文件是 dev 最优的那次保存），slot:对比损失 = 2:1，温度 0.1，正样本 5，负样本 10，阈值 0.5。`intent_slot_att=1`。
