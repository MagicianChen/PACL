# PACL：面向多意图 NLU 的预测感知对比学习

[English](README.md)

这是论文 [A Two-Stage Prediction-Aware Contrastive Learning Framework for Multi-Intent NLU](https://aclanthology.org/2024.lrec-main.157/)（Chen, Yao, Wong, and Chao，LREC-COLING 2024）的代码。[[arXiv]](https://arxiv.org/abs/2405.02925)

多意图 NLU 要对一句话同时预测其中的全部意图，并为每个词预测槽位。常见对比学习把其他句子固定成正样本或负样本，因此用不上两句话之间“共享一部分意图、又各自带有不同意图”的信息。

PACL 分两个阶段利用这种共享意图。

1. **词级预训练。** 从原始句子里抽出承载意图的词（主要是名词和形容词），配上这些词对应的意图，构成词级数据。模型在这批数据上做意图分类和常规对比学习，先学会哪些词指向哪些意图。这一阶段没有句子结构，损失是意图分类加对比损失。

2. **预测感知对比微调。** 预训练后的模型再在原始句子上做意图检测和槽位填充。其他样本不再固定为正样本或负样本：锚点还没预测对的意图，会把含有该意图的样本拉近；锚点已经预测对的意图，会把只是重复该意图的样本推远。意图标签完全相同的样本始终为正样本，完全没有共同意图的样本始终为负样本。这一阶段用意图–槽位注意力把两个任务连在一起。

![PACL 总览。上半部分是词级预训练，下半部分是预测感知对比微调。实线是正样本，虚线是负样本。](figures/overview.png)

## 结果

测试集上的 Intent 准确率 / Slot F1 / Overall 准确率。

| 数据 | 模型 | Intent | Slot F1 | Overall |
|---|---|---:|---:|---:|
| MixATIS | SLIM baseline | 78.9 | 86.1 | 45.9 |
| MixATIS | PACL | 82.7 | 86.2 | 50.1 |
| MixSNIPS | SLIM baseline | 95.8 | 96.3 | 83.4 |
| MixSNIPS | PACL | 96.6 | 96.7 | 84.9 |

SLIM baseline 是没有这两阶段对比训练的联合 BERT。PACL 一行对应本仓库里的微调 checkpoint。

## 数据

预训练和微调的数据分开存放。

```
data/pretrain/{mixatis,mixsnips}/{train,dev,test}    # 词级数据，第一阶段
data/finetune/{mixatis,mixsnips}/{train,dev,test}    # 句子级数据，第二阶段和打分
```

微调会读取微调训练集里的 `slot_probs.json`。

## Checkpoint

`main.py` 会把子任务名接到 `--model_dir` 后面，所以目录以 `_finetune` 或 `_base` 结尾。

| 脚本名称 | 目录 | 说明 |
|---|---|---|
| `mixatis_ours` | `checkpoints/mixatis_ours_finetune` | MixATIS 的 PACL 微调 checkpoint，最后一轮（`patience 0`） |
| `mixsnips_ours` | `checkpoints/mixsnips_ours_finetune` | MixSNIPS 的 PACL 微调 checkpoint（`patience 100`） |
| `mixatis_baseline` | `checkpoints/mixatis_baseline_base` | MixATIS 的 SLIM baseline，最后一轮 |
| `mixsnips_baseline` | `checkpoints/mixsnips_baseline_base` | MixSNIPS 的 SLIM baseline，最后一轮 |

## 环境

```bash
pip install -r requirements.txt
```

把 `bert-base-uncased` 放到 `./bert-base-uncased`（需要 `config.json`、`vocab.txt` 和 `pytorch_model.bin`）。训练和打分都从这里读 tokenizer。

## 打分

```bash
bash scripts/score.sh mixatis_ours
bash scripts/score.sh mixsnips_ours
bash scripts/score.sh mixatis_baseline
bash scripts/score.sh mixsnips_baseline
```

Intent、Slot、Overall 会打印出来，并写入 `logs/`。

## 训练

```bash
bash scripts/train_mixatis.sh
bash scripts/train_mixsnips.sh
```

每个脚本先做词级预训练，再做预测感知微调。新 checkpoint 写到 `models/`，不会覆盖 `checkpoints/`。

### MixATIS

预训练：1 个 epoch，batch 32，学习率 5e-5，seed 12，slot loss 系数 2，温度 0.1，负样本 10。

微调：10 个 epoch，batch 16，学习率 5e-5，seed 12，patience 0，slot loss : 对比损失 = 1 : 1.5，温度 0.05，正样本 7，负样本 5，阈值 0.5，`intent_slot_att=1`。

### MixSNIPS

预训练：3 个 epoch，batch 64，学习率 5e-5，seed 25，slot loss 系数 2，温度 0.1，负样本 10。

微调：10 个 epoch，batch 16，学习率 3e-5，seed 25，patience 100，slot loss : 对比损失 = 2 : 1，温度 0.1，正样本 5，负样本 10，阈值 0.5，`intent_slot_att=1`。

## 引用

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
