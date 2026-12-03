import argparse
import json
import os
from trainer import Trainer_multi, Trainer_multi_cl
from utils import init_logger, load_tokenizer, set_seed, MODEL_CLASSES, MODEL_PATH_MAP
from data_loader import load_and_cache_examples, load_and_cache_pretrained_examples


def main(args):
    init_logger(args)
    set_seed(args)
    tokenizer = load_tokenizer(args)
    if args.sub_task == 'multitask':
        tokenizer.add_tokens(["[DEL]", '[SORT]', '[REP]'])
    train_dataset = load_and_cache_examples(args, tokenizer, mode="train")
    train_intent_dataset = load_and_cache_pretrained_examples(args, tokenizer, mode="train")
    if args.sub_task == 'pretrain':
        dev_dataset = load_and_cache_pretrained_examples(args, tokenizer, mode="dev")
        test_dataset = load_and_cache_pretrained_examples(args, tokenizer, mode="test")
    else:
        dev_dataset = load_and_cache_examples(args, tokenizer, mode="dev")
        test_dataset = load_and_cache_examples(args, tokenizer, mode="test")

    args.model_dir = '_'.join([args.model_dir, args.sub_task])

    
    if args.multi_intent == 1:
        if args.sub_task == 'base':
            trainer = Trainer_multi(args, train_dataset, dev_dataset, test_dataset)
        elif args.sub_task == 'pretrain':
            trainer = Trainer_multi_cl(args, train_intent_dataset, dev_dataset, test_dataset)
        elif args.sub_task == 'finetune':
            data_path = os.path.join(args.data_dir, args.task, 'train')
            with open(os.path.join(data_path, 'slot_probs.json'), 'r') as f:
                slot_probs = json.load(f)
            trainer = Trainer_multi_cl(args, train_dataset, dev_dataset, test_dataset, slot_probs, train_intent_dataset=train_intent_dataset, tokenizer=tokenizer)
    else:
        raise ValueError("Only multi-intent training is supported")


    if args.do_train:
        trainer.train()

    if args.do_eval:
        trainer.load_model()
        trainer.evaluate("test")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", default=None, required=True, type=str, help="The name of the task to train")
    parser.add_argument("--sub_task", default=None, required=True, type=str, help="The name of the task to train")
    parser.add_argument("--model_dir", default=None, required=True, type=str, help="Path to save, load model")
    parser.add_argument("--checkpoint", default=None, type=str, help="the pre-trained checkpoint for model")
    parser.add_argument("--data_dir", default="./data/finetune", type=str, help="The input data dir")
    parser.add_argument("--pretrained_data_dir", default="./data/pretrain", type=str, help="The pretrained input data dir")
    parser.add_argument("--intent_label_file", default="intent_label.txt", type=str, help="Intent Label file")
    parser.add_argument("--slot_label_file", default="slot_label.txt", type=str, help="Slot Label file")
    parser.add_argument("--loss_type", default=None, type=str, help="The name of the task to train")


    parser.add_argument("--model_type", default="bert", type=str, help="Model type selected in the list: " + ", ".join(MODEL_CLASSES.keys()))
    parser.add_argument("--intent_seq", type=int, default=0, help="whether we use intent seq setting")
    parser.add_argument("--intent_slot_att", default=0,  type=int, help="The name of the task to train")
    parser.add_argument("--multi_intent", type=int, default=0, help="whether we use multi intent setting")
    parser.add_argument("--tag_intent", type=int, default=0, help="whether we can use tag to predict intent")
    parser.add_argument("--BI_tag", type=int, default=0, help='use BI sum or just B')
    parser.add_argument("--cls_token_cat", type=int, default=0, help='whether we cat the cls to the slot output of bert')
    parser.add_argument("--intent_attn", type=int, default=0, help='whether we use attention mechanism on the CLS intent output')
    parser.add_argument("--num_mask", type=int, default=4, help="assumptive number of slot in one sentence")

    parser.add_argument('--seed', type=int, default=1234, help="random seed for initialization")
    parser.add_argument("--train_batch_size", default=32, type=int, help="Batch size for training.")
    parser.add_argument("--eval_batch_size", default=128, type=int, help="Batch size for evaluation.")
    parser.add_argument("--max_seq_len", default=50, type=int, help="The maximum total input sequence length after tokenization.")
    parser.add_argument("--learning_rate", default=5e-5, type=float, help="The initial learning rate for Adam.")
    parser.add_argument("--num_train_epochs", default=10.0, type=float, help="Total number of training epochs to perform.")
    parser.add_argument("--weight_decay", default=0.0, type=float, help="Weight decay if we apply some.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1, type=float, help="Max gradient norm.")
    parser.add_argument("--max_steps", default=-1, type=int, help="If > 0: set total number of training steps to perform. Override num_train_epochs.")
    parser.add_argument("--warmup_steps", default=0, type=int, help="Linear warmup over warmup_steps.")
    parser.add_argument("--dropout_rate", default=0.2, type=float, help="Dropout for fully-connected layers")

    parser.add_argument('--logging_steps', type=int, default=500, help="Log every X updates steps.")
    parser.add_argument('--save_steps', type=int, default=200, help="Save checkpoint every X updates steps.")

    parser.add_argument("--do_train", action="store_true", help="Whether to run training.")
    parser.add_argument("--do_eval", action="store_true", help="Whether to run eval on the test set.")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")

    parser.add_argument("--del_loss", action="store_true", help="Whether to run training.")
    parser.add_argument("--sort_loss", action="store_true", help="Whether to run eval on the test set.")
    parser.add_argument("--rep_loss", action="store_true", help="Avoid using CUDA when available")
    parser.add_argument("--reset_compress_weight", action="store_true", help="Avoid using CUDA when available")


    parser.add_argument("--ignore_index", default=0, type=int,
                        help='Specifies a target value that is ignored and does not contribute to the input gradient')

    parser.add_argument('--slot_loss_coef', type=float, default=1.0, help='Coefficient for the slot loss.')
    parser.add_argument('--tag_intent_coef', type=float, default=1.0, help='Coefficient for the tag intent loss')
    parser.add_argument('--balance_intent', type=float, default=0, help='Multiply positive intent BCE terms by this weight')
    parser.add_argument('--cl_weight', type=float, default=None, help='Contrastive loss weight at finetune')
    parser.add_argument('--neg_k', type=int, default=None, help='Number of negative samples per anchor')
    parser.add_argument('--pos_k', type=int, default=None, help='Number of positive samples per anchor')
    parser.add_argument('--pred_threshold', type=float, default=0.5, help='Threshold for treating an intent as already predicted')
    parser.add_argument('--temperature', type=float, default=0.05, help='Contrastive loss temperature')
    parser.add_argument('--loss_form', type=str, default='paper', choices=['paper', 'original'], help='Contrastive loss variant')

    # CRF option
    parser.add_argument("--use_crf", action="store_true", help="Whether to use CRF")
    parser.add_argument("--slot_pad_label", default="PAD", type=str, help="Pad token for slot label pad (to be ignore when calculate loss)")

    parser.add_argument("--patience", default=0, type=int, help="The initial learning rate for Adam.")

    args = parser.parse_args()

    args.model_name_or_path = MODEL_PATH_MAP[args.model_type]
    main(args)
