import os
import logging
from tqdm import tqdm, trange
import itertools as it
from functools import reduce
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, WeightedRandomSampler, ConcatDataset
from transformers import BertConfig, AdamW, get_linear_schedule_with_warmup

from utils import MODEL_CLASSES, compute_metrics, get_intent_labels, get_slot_labels, compute_metrics_multi_intent
import copy
from seqeval.metrics.sequence_labeling import get_entities
import random
import torch.nn.functional as F

FLAG = False
logger = logging.getLogger(__name__)

class Trainer_multi_cl(object):
    def __init__(self, args, train_dataset=None, dev_dataset=None, test_dataset=None, slot_probs=None, text_lines=None, train_intent_dataset=None, tokenizer=None):
        self.args = args
        self.train_dataset = train_dataset
        self.pad_token_label_id = args.ignore_index
        self.dev_dataset = dev_dataset
        self.test_dataset = test_dataset
        self.slot_probs = slot_probs
        self.text_lines = text_lines
        self.tokenizer = tokenizer
        # set of intents
        self.intent_label_lst = get_intent_labels(args)
        # self.label_dataset = self.build_label_datset(self.intent_label_lst)
        # build dict for CL
        intent_dict = {}
        for i in range(len(train_dataset)):
            tmp_intent = '#'.join(
                [self.intent_label_lst[j] for j in range(train_dataset[i][4].shape[0]) if train_dataset[i][4][j] == 1])
            if tmp_intent not in intent_dict.keys():
                intent_dict[tmp_intent] = [i]
            else:
                intent_dict[tmp_intent].append(i)
        self.train_intent_dataset = train_intent_dataset
        self.intent_dict = intent_dict
        if self.args.sub_task == "pretrain":
            self.cl_weight = 1
            self.ce_weight = 0.1
            self.random_k = 2
            self.neg_k = 10
        else:
            self.cl_weight = 1
            self.ce_weight = 1
            self.random_k = 5
            self.neg_k = 10
        self.pos_k = self.random_k
        if getattr(self.args, "cl_weight", None) is not None:
            self.cl_weight = self.args.cl_weight
        if getattr(self.args, "neg_k", None) is not None:
            self.neg_k = self.args.neg_k
        if getattr(self.args, "pos_k", None) is not None:
            self.pos_k = self.args.pos_k
        self.temperature = getattr(self.args, "temperature", 0.05)
        # set of slots
        self.slot_label_lst = get_slot_labels(args)
        # Use cross entropy ignore index as padding label id so that only real label ids contribute to the loss later
        self.config_class, self.model_class, _ = MODEL_CLASSES[args.model_type]
        self.config = self.config_class.from_pretrained(args.model_name_or_path, finetuning_task=args.task)
        self.model = self.model_class.from_pretrained(args.checkpoint if args.sub_task == "finetune" else args.model_name_or_path,
                                                      config=self.config,
                                                      args=args,
                                                      intent_label_lst=self.intent_label_lst,
                                                      slot_label_lst=self.slot_label_lst)

        # GPU or CPU
        self.device = "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
        self.model.to(self.device)

        self.n_gpu = torch.cuda.device_count()
        if self.n_gpu > 1:
            self.model = torch.nn.DataParallel(self.model)

    def label_embedding(self):
        self.model.eval()

        with torch.no_grad():
            inputs = {'input_ids': self.label_dataset[0].to(self.device),
                      'attention_mask': self.label_dataset[1].to(self.device)}
            if self.args.model_type != 'distilbert':
                inputs['token_type_ids'] = self.label_dataset[2].to(self.device)
            outputs = self.model(**inputs)
        return outputs.detach()

    def contrastive(self,
                    logits,
                    pos_logits=None,
                    neg_logits=None,
                    intent_labels=None,
                    intent_pos_labels=None,
                    intent_neg_labels=None,
                    intent_probs=None,
                    slot_labels=None,
                    slot_pos_logits=None,
                    slot_neg_logits=None,
                    slot_hidden_state=None,
                    intent_token=None,
                    ):
        loss = []
        loss2 = []

        # slot_pos_labels = [torch.argmax(slot_pos_logits[i], dim=2) for i in range(logits.shape[0])]
        # slot_neg_labels = [torch.argmax(slot_neg_logits[i], dim=2) for i in range(logits.shape[0])]
        #
        # ori_slot_sim = torch.exp(F.cosine_similarity(slot_hidden_state, logits, dim=-1) / 0.05)
        use_paper = getattr(self.args, "loss_form", "paper") != "original"
        for i in range(logits.shape[0]):
            if self.args.loss_type != 'cosine':
                continue
            anchor = logits[i][0]
            if not use_paper:
                weights1 = F.softmax(torch.tensor(
                    [torch.mean(intent_probs[i][torch.nonzero(intent_neg_labels[i][j])].view(-1)).item()
                     for j in range(intent_neg_labels[i].shape[0])])).to(self.device)
                pos_sim = torch.exp(F.cosine_similarity(
                    anchor.unsqueeze(0).repeat(pos_logits[i].shape[0], 1),
                    pos_logits[i][:, 0, :], dim=-1) / self.temperature)
                neg_sim = torch.sum(torch.exp(
                    F.cosine_similarity(anchor.unsqueeze(0).repeat(neg_logits[i].shape[0], 1),
                                        neg_logits[i][:, 0, :], dim=-1) / self.temperature) * weights1 * weights1.shape[0])
                weights2 = F.softmax(torch.tensor(
                    [(1 - reduce(lambda x, y: x * y,
                                 intent_probs[i][torch.nonzero((intent_pos_labels[i][j] == 1) * (intent_labels[i] == 1))].view(-1)))
                     * (torch.sum(torch.nonzero(intent_labels[i] * intent_pos_labels[i][j])) / torch.sum(
                        torch.nonzero(intent_labels[i]))).item()
                     for j in range(intent_pos_labels[i].shape[0])])).to(self.device)
                loss.append(torch.sum(torch.stack(
                    [-torch.log(pos_sim[j] / (neg_sim + pos_sim[j])) * weights2[j] for j in range(pos_sim.shape[0])])))
                continue
            neg_score = []
            for j in range(intent_neg_labels[i].shape[0]):
                idx = torch.nonzero(intent_neg_labels[i][j] > 0.5, as_tuple=False).view(-1)
                if idx.numel() == 0:
                    neg_score.append(intent_probs[i].new_tensor(0.0))
                else:
                    neg_score.append(intent_probs[i][idx].mean())
            w_n = torch.softmax(torch.stack(neg_score), dim=0)

            anchor_idx = torch.nonzero(intent_labels[i] > 0.5, as_tuple=False).view(-1)
            n_anchor = max(int(anchor_idx.numel()), 1)
            pos_score = []
            for j in range(intent_pos_labels[i].shape[0]):
                inter = torch.nonzero(
                    (intent_pos_labels[i][j] > 0.5) * (intent_labels[i] > 0.5), as_tuple=False).view(-1)
                if inter.numel() == 0:
                    pos_score.append(intent_probs[i].new_tensor(0.0))
                else:
                    prod = intent_probs[i][inter].clamp(min=1e-6, max=1.0).prod()
                    alpha = inter.numel() / n_anchor
                    pos_score.append((1 - prod) * alpha)
            w_p = torch.softmax(torch.stack(pos_score), dim=0)

            f_p = torch.exp(F.cosine_similarity(anchor.unsqueeze(0), pos_logits[i][:, 0, :], dim=-1) / self.temperature)
            f_n = torch.exp(F.cosine_similarity(anchor.unsqueeze(0), neg_logits[i][:, 0, :], dim=-1) / self.temperature)
            denom = (w_p * f_p).sum() + (w_n * f_n).sum()
            loss.append(-(w_p * f_p).clamp(min=1e-8).log().sum() + w_p.numel() * denom.clamp(min=1e-8).log())

                # neg_labels = torch.cat((slot_pos_labels[i], slot_neg_labels[i]), dim=0)
                # isLabels = 1 * (slot_labels[i][1:].unsqueeze(0).repeat(neg_labels.shape[0], 1) != neg_labels)
                #
                # neg_slot_logits = torch.cat((pos_logits[i], neg_logits[i]), dim=0)
                # neg_slot_sim = torch.exp(F.cosine_similarity(slot_hidden_state[i, 1:, :].unsqueeze(0).repeat(neg_slot_logits.shape[0], 1, 1), neg_slot_logits[:, 1:, :], dim=-1) / 0.05)
                #
                # isPosLabels = 1 * (isLabels != 1)
                # neg_probs = torch.cat((slot_pos_logits[i], slot_neg_logits[i]), dim=0)
                # neg_probs = F.softmax(neg_probs, dim=-1)
                #
                #
                # neg_probs = isLabels * torch.gather(neg_probs, 2, slot_labels[i][1: ].unsqueeze(0).repeat(
                #     neg_probs.shape[0], 1).reshape(neg_probs.shape[0], neg_probs.shape[1], 1)).squeeze() + isPosLabels * (1-torch.gather(
                #     neg_probs, 2, slot_labels[i][1:].unsqueeze(0).repeat(neg_probs.shape[0], 1).reshape(neg_probs.shape[0], neg_probs.shape[1], 1)).squeeze())
                #
                # # neg_probs = torch.gather(neg_probs, 2, slot_labels[i][1:].unsqueeze(0).repeat(neg_probs.shape[0], 1).reshape(neg_probs.shape[0], neg_probs.shape[1], 1)).squeeze()
                #
                # sum_neg_slot_sim = torch.sum(neg_slot_sim * neg_probs ,dim=0)
                # slot_contra_loss = -torch.log(ori_slot_sim[i, 1:] / (ori_slot_sim[i, 1:] + sum_neg_slot_sim))
                # # isPosLabels = 1 * (isLabels != 1)
                # # slot_sim = -torch.log(neg_slot_sim / (neg_slot_sim + sum_neg_slot_sim.unsqueeze(0).repeat(neg_slot_sim.shape[0], 1)))
                # # slot_sim = slot_sim * isPosLabels
                # #
                # # slot_contra_loss += torch.sum(slot_sim, dim=0)
                # loss2.append(torch.sum(slot_contra_loss[slot_labels[i, 1:]>0]))

        loss = torch.mean(torch.stack(loss)) # atis: 7, snips:10
        # loss2 = 0.1 * torch.mean(torch.stack(loss2))
        return loss

    def pretrain_contrastive(self, logits, pos_logits=None, neg_logits=None):
        pos_logits = torch.stack(pos_logits)
        neg_logits = torch.stack(neg_logits)
        pos_cosine = F.cosine_similarity(logits[:, 0, :].unsqueeze(1).repeat(1, pos_logits.shape[1], 1),
                                         pos_logits[:, :, 0, :], dim=-1)
        pos_sim = torch.exp(pos_cosine / self.temperature).squeeze()
        neg_sim = torch.sum(torch.exp(
                F.cosine_similarity(logits[:, 0, : ].unsqueeze(1).repeat(1, neg_logits.shape[1], 1),
                                    neg_logits[:, :, 0, :], dim=-1) / self.temperature), dim=1)

        loss = torch.mean(-torch.log(pos_sim / (neg_sim + pos_sim)))

        return loss

    def list_intent(self, sample_intents):
        all_intents = []
        for length in range(1, len(sample_intents) + 1):
            for intents in it.combinations(sample_intents, length):
                all_intents.append('#'.join(intents))

        return all_intents

    def train(self):
        logger.info(vars(self.args))
        train_sampler = RandomSampler(self.train_dataset)

        train_dataloader = DataLoader(self.train_dataset, sampler=train_sampler, batch_size=self.args.train_batch_size)
        # train_dataloader = DataLoader(self.train_dataset, batch_size=self.args.train_batch_size, shuffle=False)

        if self.args.max_steps > 0:
            t_total = self.args.max_steps
            self.args.num_train_epochs = self.args.max_steps // (len(train_dataloader) // self.args.gradient_accumulation_steps) + 1
        else:
            t_total = len(train_dataloader) // self.args.gradient_accumulation_steps * self.args.num_train_epochs

        # Prepare optimizer and schedule (linear warmup and decay)
        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
             'weight_decay': self.args.weight_decay},
            {'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        optimizer = AdamW(optimizer_grouped_parameters, lr=self.args.learning_rate, eps=self.args.adam_epsilon)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=self.args.warmup_steps, num_training_steps=t_total)

        # Train!
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", len(self.train_dataset))
        logger.info("  Num Epochs = %d", self.args.num_train_epochs)
        logger.info("  Total train batch size = %d", self.args.train_batch_size)
        logger.info("  Gradient Accumulation steps = %d", self.args.gradient_accumulation_steps)
        logger.info("  Total optimization steps = %d", t_total)
        logger.info("  Logging steps = %d", self.args.logging_steps)
        logger.info("  Save steps = %d", self.args.save_steps)

        global_step = 0
        tr_loss = 0.0
        self.model.zero_grad()

        train_iterator = trange(int(self.args.num_train_epochs), desc="Epoch")

        step_per_epoch = max((len(train_dataloader) // max(self.args.gradient_accumulation_steps, 1)) // 2, 1)

        # record the evaluation loss
        eval_acc = 0.0
        MAX_RECORD = self.args.patience
        num_eval = -1
        eval_result_record = (num_eval, eval_acc)
        flag = False
        weight = np.ones(len(self.train_dataset))
        for epoch in train_iterator:
            if self.args.sub_task == "pretrain":
                train_sampler = WeightedRandomSampler(weight, num_samples=len(self.train_dataset), replacement=False)
                train_dataloader = DataLoader(self.train_dataset, sampler=train_sampler,
                                              batch_size=self.args.train_batch_size)
            epoch_iterator = tqdm(train_dataloader, desc="Iteration", disable=FLAG)
            for step, batch in enumerate(epoch_iterator):
                self.model.train()
                sample_idx = batch[0].numpy().tolist()
                batch = batch[1:]
                batch = tuple(t.to(self.device) for t in batch)  # GPU or CPU
                inputs = {'input_ids': batch[0],
                          'attention_mask': batch[1],
                          'intent_label_ids': batch[3],
                          'slot_labels_ids': batch[4],
                          'intent_token_ids': batch[5],
                          'B_tag_mask': batch[6],
                          'BI_tag_mask': batch[7],
                          'tag_intent_label': batch[8]}
                if self.args.model_type != 'distilbert':
                    inputs['token_type_ids'] = batch[2]
                outputs = self.model(**inputs)
                if self.args.intent_slot_att:
                    compress_loss = outputs[0][1]
                    loss = outputs[0][0]
                else:
                    loss = outputs[0]

                # CL
                intent_logits = outputs[1][0]
                intent_preds = intent_logits.detach()
                pred_threshold = getattr(self.args, "pred_threshold", 0.5)
                intent_preds = torch.as_tensor(intent_preds > pred_threshold, dtype=torch.int32)
                for idx in range(intent_logits.shape[0]):
                    weight[sample_idx[idx]] = torch.mean(torch.tensor([1-intent_logits[idx][i] for i in range(intent_logits.shape[1]) if batch[3][idx][i]==1])).item()
                # print('intent_preds:{}'.format(intent_preds))
                slot_logits = outputs[1][1]
                # print('slot logits:{}'.format(slot_logits))

                neg_index = []
                pos_index = []
                pos_num = []
                for i in range(batch[3].shape[0]):
                    sample_intents = [self.intent_label_lst[j] for j in range(batch[3][i].shape[0]) if (batch[3][i][j] == 1 and intent_preds[i][j] != 1)]
                    if sample_intents == [] or self.args.sub_task == "pretrain":
                        sample_intents = ['#'.join(
                            [self.intent_label_lst[j] for j in range(batch[3][i].shape[0]) if batch[3][i][j] == 1])]
                    else:
                        sample_intents = self.list_intent(sample_intents)

                    if self.args.sub_task == "pretrain":
                        random_idx = np.random.choice(self.intent_dict[sample_intents[0]], 1, replace=False)
                        pos_index += random_idx.tolist()
                        pos_num.append(random_idx.shape[0])
                    else:
                        if len(sample_intents) != 1:
                            pre_length = len(pos_index)
                            sample_data = []
                            for tmp_intent in sample_intents:
                                if tmp_intent in self.intent_dict.keys():
                                    sample_data += copy.deepcopy(self.intent_dict[tmp_intent])
                            if len(sample_data) >= self.pos_k:
                                random_idx = np.random.choice(sample_data, self.pos_k,
                                                              replace=False)
                                pos_index += random_idx.tolist()
                            else:
                                pos_index += sample_data
                            pos_num.append(len(pos_index) - pre_length)
                        else:
                            pool = self.intent_dict[sample_intents[0]]
                            if len(pool) >= self.pos_k:
                                random_idx = np.random.choice(pool, self.pos_k, replace=False)
                                pos_index += random_idx.tolist()
                                pos_num.append(random_idx.shape[0])
                            else:
                                pos_index += pool
                                pos_num.append(len(pool))

                    # sample_intents = [self.intent_label_lst[j] for j in range(batch[3][i].shape[0]) if batch[3][i][j] == 1]
                    # sample_intents = self.list_intent(sample_intents)

                    random_intent = [intent for intent in self.intent_dict.keys() if intent not in sample_intents]
                    random.shuffle(random_intent)
                    neg_index += [random.choice(self.intent_dict[intent]) for intent in random_intent[:self.neg_k]]

                    assert len(neg_index) % self.neg_k == 0

                sample_dataset = self.train_dataset
                inputs = {
                    'input_ids': torch.stack([sample_dataset[j][1] for j in pos_index]).to(self.device),
                    'attention_mask': torch.stack([sample_dataset[j][2] for j in pos_index]).to(
                        self.device),
                    'token_type_ids': torch.stack([sample_dataset[j][3] for j in pos_index]).to(
                        self.device),
                    'intent_label_ids': torch.stack([sample_dataset[j][4] for j in pos_index]).to(
                        self.device),
                    'slot_labels_ids': torch.stack([sample_dataset[j][5] for j in pos_index]).to(
                        self.device),
                    'intent_token_ids': torch.stack([sample_dataset[j][6] for j in pos_index]).to(
                        self.device),
                    'B_tag_mask': torch.stack([sample_dataset[j][7] for j in pos_index]).to(
                        self.device),
                    'BI_tag_mask': torch.stack([sample_dataset[j][8] for j in pos_index]).to(
                        self.device),
                    'tag_intent_label': torch.stack([sample_dataset[j][9] for j in pos_index]).to(
                        self.device),
                    'origin_logits': torch.cat([outputs[-2][j].unsqueeze(0).repeat(pos_num[j] ,1 ,1)
                                                  for j in range(len(pos_num))], dim=0)}
                pos_outputs = self.model(**inputs)
                pos_hidden_state = [pos_outputs[-1][sum(pos_num[:i]): sum(pos_num[:i + 1])] for i in
                                    range(len(pos_num))]
                pos_labels = [inputs['intent_label_ids'][sum(pos_num[:i]): sum(pos_num[:i+1])] for i in range(len(pos_num))]
                if self.args.intent_slot_att:
                    slot_pos_logits = pos_outputs[-3][1].detach()
                    slot_pos_logits = [slot_pos_logits[sum(pos_num[:i]): sum(pos_num[:i+1])] for i in range(outputs[-1].shape[0])]
                else:
                    slot_pos_logits = None
                assert len(pos_hidden_state) == outputs[-1].shape[0]

                inputs = {'input_ids': torch.stack([sample_dataset[j][1] for j in neg_index]).to(self.device),
                          'attention_mask': torch.stack([sample_dataset[j][2] for j in neg_index]).to(self.device),
                          'token_type_ids': torch.stack([sample_dataset[j][3] for j in neg_index]).to(
                              self.device),
                          'intent_label_ids': torch.stack([sample_dataset[j][4] for j in neg_index]).to(
                              self.device),
                          'slot_labels_ids': torch.stack([sample_dataset[j][5] for j in neg_index]).to(self.device),
                          'intent_token_ids': torch.stack([sample_dataset[j][6] for j in neg_index]).to(
                              self.device),
                          'B_tag_mask': torch.stack([sample_dataset[j][7] for j in neg_index]).to(self.device),
                          'BI_tag_mask': torch.stack([sample_dataset[j][8] for j in neg_index]).to(self.device),
                          'tag_intent_label': torch.stack([sample_dataset[j][9] for j in neg_index]).to(
                              self.device),
                          'origin_logits': outputs[-2].unsqueeze(1).repeat(1, self.neg_k, 1, 1).reshape(-1, outputs[-2].shape[1], outputs[-2].shape[2])}
                neg_outputs = self.model(**inputs)
                neg_hidden_state = [neg_outputs[-1][i * self.neg_k:(i + 1) * self.neg_k] for i in range(outputs[-1].shape[0])]
                if self.args.intent_slot_att:
                    slot_neg_logits = neg_outputs[-3][1].detach()
                    slot_neg_logits = [slot_neg_logits[i*self.neg_k:(i+1)*self.neg_k] for i in range(outputs[-1].shape[0])]
                else:
                    slot_neg_logits = None
                neg_labels = [inputs['intent_label_ids'][i * self.neg_k:(i + 1) * self.neg_k] for i in range(outputs[-1].shape[0])]

                if self.args.sub_task == "pretrain":
                    contra_loss = self.pretrain_contrastive(outputs[-1], pos_hidden_state, neg_hidden_state)
                else:
                    contra_loss = self.contrastive(outputs[-1], pos_hidden_state, neg_hidden_state, batch[3],
                                    pos_labels, intent_neg_labels=neg_labels, intent_probs=intent_logits.detach(), slot_labels=batch[4],
                                    slot_pos_logits=slot_pos_logits, slot_neg_logits=slot_neg_logits,
                                    slot_hidden_state=outputs[-2], intent_token=batch[5])

                if self.n_gpu > 1:
                    loss = loss.mean()

                epoch_iterator.set_postfix(loss=loss.item())

                loss = self.ce_weight * loss + contra_loss * self.cl_weight

                if self.args.gradient_accumulation_steps > 1:
                    loss = loss / self.args.gradient_accumulation_steps

                loss.backward()

                if self.args.intent_slot_att:
                    if hasattr(self.model, 'module'):
                        for p in self.model.module.multi_intent_classifier.parameters():
                            p.requires_grad = False
                    else:
                        for p in self.model.multi_intent_classifier.parameters():
                            p.requires_grad = False

                    if self.args.gradient_accumulation_steps > 1:
                        compress_loss = compress_loss / self.args.gradient_accumulation_steps

                    if self.n_gpu > 1:
                        compress_loss = compress_loss.mean()
                    compress_loss.backward()

                    if hasattr(self.model, 'module'):
                        for p in self.model.module.multi_intent_classifier.parameters():
                            p.requires_grad = True
                    else:
                        for p in self.model.multi_intent_classifier.parameters():
                            p.requires_grad = True

                tr_loss += loss.item()
                if (step + 1) % self.args.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)

                    optimizer.step()
                    scheduler.step()  # Update learning rate schedule
                    self.model.zero_grad()
                    global_step += 1

                    # if self.args.logging_steps > 0 and global_step % self.args.logging_steps == 0:
                    if self.args.logging_steps > 0 and global_step % step_per_epoch == 0 and self.args.sub_task == "finetune":
                        logger.info("***** Training Step %d *****", step)
                        logger.info("  total_loss = %f", loss.item())

                        dev_result = self.evaluate("dev")
                        test_result = self.evaluate("test")
                        num_eval += 1
                        if self.args.patience != 0:
                            if dev_result['intent_slot_acc'] > eval_result_record[1]:
                                self.save_model()
                                eval_result_record = (num_eval, dev_result['intent_slot_acc'])
                            # else:
                            #     cur_num_eval = eval_result_record[0]
                            #     if num_eval - cur_num_eval >= MAX_RECORD:
                            #         # it has been ok
                            #         logger.info(' EARLY STOP Evaluate: at {}, best eval {} intent_slot_acc: {} '.format(num_eval, cur_num_eval, eval_result_record[1]))
                            #         flag = True
                            #         break
                        else:
                            self.save_model()



                        # we check whether there is an overfitting issue for mixsnips


                    # if self.args.save_steps > 0 and global_step % self.args.save_steps == 0:
                    #     self.save_model()
                    
                if 0 < self.args.max_steps < global_step:
                    epoch_iterator.close()
                    break


            if self.args.sub_task == "pretrain":
                self.save_model()

            if self.args.reset_compress_weight:
                if type(self.model) == torch.nn.DataParallel:
                    self.model.module.slot_compree_classifier.reset_params()
                else:
                    self.model.slot_compree_classifier.reset_params()
            if flag:
                train_iterator.close()
                break

            if 0 < self.args.max_steps < global_step:
                train_iterator.close()
                break

        return global_step, tr_loss / global_step

    def evaluate(self, mode):
        if mode == 'test':
            dataset = self.test_dataset
        elif mode == 'dev':
            dataset = self.dev_dataset
        else:
            raise Exception("Only dev and test dataset available")

        eval_sampler = SequentialSampler(dataset)
        eval_dataloader = DataLoader(dataset, sampler=eval_sampler, batch_size=self.args.eval_batch_size)

        # Eval!
        logger.info("***** Running evaluation on %s dataset *****", mode)
        logger.info("  Num examples = %d", len(dataset))
        logger.info("  Batch size = %d", self.args.eval_batch_size)
        eval_loss = 0.0
        nb_eval_steps = 0
        intent_preds = None
        slot_preds = None
        intent_token_preds = None
        out_intent_label_ids = None
        out_slot_labels_ids = None
        out_intent_token_ids = None
        
        tag_intent_preds = None
        out_tag_intent_ids = None
        

        self.model.eval()

        for batch in tqdm(eval_dataloader, desc="Evaluating", disable=FLAG):
            batch = batch[1:]
            batch = tuple(t.to(self.device) for t in batch)
            with torch.no_grad():
                inputs = {'input_ids': batch[0],
                          'attention_mask': batch[1],
                          'intent_label_ids': batch[3],
                          'slot_labels_ids': batch[4],
                          'intent_token_ids': batch[5],
                          'B_tag_mask': batch[6],
                          'BI_tag_mask': batch[7],
                          'tag_intent_label': batch[8]}
                if self.args.model_type != 'distilbert':
                    inputs['token_type_ids'] = batch[2]
                outputs = self.model(**inputs)
                if self.args.intent_seq and self.args.tag_intent:
                    tmp_eval_loss, (intent_logits, slot_logits, intent_token_logits, tag_intent_logits) = outputs[:2]
                elif self.args.intent_seq:
                    tmp_eval_loss, (intent_logits, slot_logits, intent_token_logits) = outputs[:2]
                elif self.args.tag_intent:
                    tmp_eval_loss, (intent_logits, slot_logits, tag_intent_logits) = outputs[:2]
                else:
                    tmp_eval_loss, (intent_logits, slot_logits) = outputs[:2]

#                 eval_loss += tmp_eval_loss.mean().item()
#             nb_eval_steps += 1
            # ============================ Intent prediction =============================
            if intent_preds is None:
                intent_preds = intent_logits.detach().cpu().numpy()
                out_intent_label_ids = inputs['intent_label_ids'].detach().cpu().numpy()
            else:
                intent_preds = np.append(intent_preds, intent_logits.detach().cpu().numpy(), axis=0)
                out_intent_label_ids = np.append(
                    out_intent_label_ids, inputs['intent_label_ids'].detach().cpu().numpy(), axis=0)

            # ============================= Slot prediction ==============================
            if slot_preds is None:
                if self.args.use_crf:
                    # decode() in `torchcrf` returns list with best index directly
                    slot_preds = np.array(self.model.crf.decode(slot_logits))
                else:
                    slot_preds = slot_logits.detach().cpu().numpy()

                out_slot_labels_ids = inputs["slot_labels_ids"].detach().cpu().numpy()
            else:
                if self.args.use_crf:
                    slot_preds = np.append(slot_preds, np.array(self.model.crf.decode(slot_logits)), axis=0)
                else:
                    slot_preds = np.append(slot_preds, slot_logits.detach().cpu().numpy(), axis=0)#change axis from 0 to 1 for transpose

                out_slot_labels_ids = np.append(out_slot_labels_ids, inputs["slot_labels_ids"].detach().cpu().numpy(), axis=0)
            
            # ============================== Intent Token Seq =============================
            if self.args.intent_seq:
                if intent_token_preds is None:
                    if self.args.use_crf:
                        intent_token_preds = np.array(self.model.crf.decode(intent_token_logits))
                    else:
                        intent_token_preds = intent_token_logits.detach().cpu().numpy()

                    out_intent_token_ids = inputs["intent_token_ids"].detach().cpu().numpy()
                else:
                    if self.args.use_crf:
                        intent_token_preds = np.append(intent_token_preds, np.array(self.model.crf.decode(intent_token_logits)), axis=0)
                    else:
                        intent_token_preds = np.append(intent_token_preds, intent_token_logits.detach().cpu().numpy(), axis=0)

                    out_intent_token_ids = np.append(out_intent_token_ids, inputs["intent_token_ids"].detach().cpu().numpy(), axis=0)
        
            # slot_preds: (64 * n, 50, 74)    
        
#         eval_loss = eval_loss / nb_eval_steps
#         results = {
#             "loss": eval_loss
#         }

        # Intent result
        # (batch_size, )
        # intent_preds = np.argmax(intent_preds, axis=1)
        # (batch_size, num_intents)
        # we set the threshold to 0.5
        intent_preds = torch.as_tensor(intent_preds > 0.5, dtype=torch.int32)

        # Slot result
        # (batch_size, seq_len)
        if not self.args.use_crf:
            slot_preds = np.argmax(slot_preds, axis=2)
        slot_label_map = {i: label for i, label in enumerate(self.slot_label_lst)}
        out_slot_label_list = [[] for _ in range(out_slot_labels_ids.shape[0])]
        slot_preds_list = [[] for _ in range(out_slot_labels_ids.shape[0])]
        
        B_tag_mask_pred = []
        BI_tag_mask_pred = []
        
        # generate mask
        for i in range(out_slot_labels_ids.shape[0]):
            # record the padding position
            pos_offset = [0 for _ in range(out_slot_labels_ids.shape[1])]
            pos_cnt = 0
            padding_recording = [0 for _ in range(out_slot_labels_ids.shape[1])]
            
            for j in range(out_slot_labels_ids.shape[1]):
                if out_slot_labels_ids[i, j] != self.pad_token_label_id:
                    out_slot_label_list[i].append(slot_label_map[out_slot_labels_ids[i][j]])
                    slot_preds_list[i].append(slot_label_map[slot_preds[i][j]]) #change the position of i&j for transpose
                    pos_offset[pos_cnt+1] = pos_offset[pos_cnt]
                    pos_cnt += 1
                else:
                    pos_offset[pos_cnt] = pos_offset[pos_cnt] + 1
                    padding_recording[j] = 1
                    

            entities = get_entities(slot_preds_list[i])
            entities = [tag for entity_idx, tag in enumerate(entities) if slot_preds_list[i][tag[1]].startswith('B')]
            
            if len(entities) > self.args.num_mask:
                entities = entities[:self.args.num_mask]
            
            entity_masks = []
            
            for entity_idx, entity in enumerate(entities):
                entity_mask = [0 for _ in range(out_slot_labels_ids.shape[1])]
                start_idx = entity[1] + pos_offset[entity[1]]
                end_idx = entity[2] + pos_offset[entity[2]] + 1
                if self.args.BI_tag:
                    entity_mask[start_idx:end_idx] = [1] * (end_idx - start_idx)
                    for padding_idx in range(start_idx, end_idx):
                        if padding_recording[padding_idx]:
                            entity_mask[padding_idx] = 0
                else:
                    entity_mask[start_idx] = 1
                    
                entity_masks.append(entity_mask)
            
            for extra_idx in range(self.args.num_mask - len(entity_masks)):
                entity_masks.append([
                    0 for _ in range(out_slot_labels_ids.shape[1])
                ])

            
            if self.args.BI_tag:
                BI_tag_mask_pred.append(entity_masks)
            else:
                B_tag_mask_pred.append(entity_masks)
                
        if self.args.BI_tag:
            BI_tag_mask_pred_tensor = torch.FloatTensor(BI_tag_mask_pred)
        else:
            B_tag_mask_pred_tensor = torch.FloatTensor(B_tag_mask_pred)
        
        BI_tag_mask_pred_input = None
        B_tag_mask_pred_input = None
        
        for eval_idx, batch in tqdm(enumerate(eval_dataloader), desc="Evaluating", disable=FLAG):
            if self.args.BI_tag:
                BI_tag_mask_pred_input = BI_tag_mask_pred_tensor[eval_idx*self.args.eval_batch_size:(eval_idx+1)*self.args.eval_batch_size]
            else:
                B_tag_mask_pred_input = B_tag_mask_pred_tensor[eval_idx*self.args.eval_batch_size:(eval_idx+1)*self.args.eval_batch_size]

            batch = batch[1:]
            batch = tuple(t.to(self.device) for t in batch)
            with torch.no_grad():
                inputs = {'input_ids': batch[0],
                          'attention_mask': batch[1],
                          'intent_label_ids': batch[3],
                          'slot_labels_ids': batch[4],
                          'intent_token_ids': batch[5],
                          'B_tag_mask': B_tag_mask_pred_input,
                          'BI_tag_mask': BI_tag_mask_pred_input,
                          'tag_intent_label': batch[8]}
                if self.args.model_type != 'distilbert':
                    inputs['token_type_ids'] = batch[2]
                    outputs = self.model(**inputs)
                if self.args.intent_seq and self.args.tag_intent:
                    tmp_eval_loss, (intent_logits, slot_logits, intent_token_logits, tag_intent_logits) = outputs[:2]
                elif self.args.intent_seq:
                    tmp_eval_loss, (intent_logits, slot_logits, intent_token_logits) = outputs[:2]
                elif self.args.tag_intent:
                    tmp_eval_loss, (intent_logits, slot_logits, tag_intent_logits) = outputs[:2]
                else:
                    tmp_eval_loss, (intent_logits, slot_logits) = outputs[:2]
                # if mode == 'test':
                #     print(eval_idx, ' ', tmp_eval_loss)
                eval_loss += tmp_eval_loss[0].mean().item() if isinstance(tmp_eval_loss, tuple) else tmp_eval_loss.mean().item()
            nb_eval_steps += 1
            
            if self.args.tag_intent:
                size_1 = inputs['tag_intent_label'].size(0)
                size_2 = inputs['tag_intent_label'].size(1)
                
                if tag_intent_preds is None:
                    tag_intent_preds = tag_intent_logits.view(size_1, size_2, -1).detach().cpu().numpy()
                    out_tag_intent_ids = inputs['tag_intent_label'].detach().cpu().numpy()
                else:
                    tag_intent_preds = np.append(tag_intent_preds, tag_intent_logits.view(size_1, size_2, -1).detach().cpu().numpy(), axis=0)
#                     print('out_tag_intent_ids shape: ', out_tag_intent_ids.shape)
#                     print('tag_intent_label shape: ', inputs['tag_intent_label'].shape)
                    out_tag_intent_ids = np.append(
                        out_tag_intent_ids, inputs['tag_intent_label'].detach().cpu().numpy(), axis=0)
                
        
        eval_loss = eval_loss / nb_eval_steps
        results = {
            "loss": eval_loss
        }
        
        intent_token_map = {i: label for i, label in enumerate(self.intent_label_lst)}
        out_intent_token_list = None
        intent_token_preds_list = None
        # ============================= Intent Seq Prediction ============================
        if self.args.intent_seq:
            if not self.args.use_crf:
                intent_token_preds = np.argmax(intent_token_preds, axis=2)
            out_intent_token_list = [[] for _ in range(out_intent_token_ids.shape[0])]
            intent_token_preds_list = [[] for _ in range(out_intent_token_ids.shape[0])]

            for i in range(out_intent_token_ids.shape[0]):
                for j in range(out_intent_token_ids.shape[1]):
                    if out_intent_token_ids[i, j] != self.pad_token_label_id:
                        out_intent_token_list[i].append(intent_token_map[out_intent_token_ids[i][j]])
                        intent_token_preds_list[i].append(intent_token_map[intent_token_preds[i][j]])
        
        out_tag_intent_list = None
        tag_intent_preds_list = None
        # ============================ Tag Intent Prediction ==============================
        if self.args.tag_intent:
            tag_intent_preds = np.argmax(tag_intent_preds, axis=2)
            out_tag_intent_list = [[] for _ in range(out_tag_intent_ids.shape[0])]
            tag_intent_preds_list = [[] for _ in range(out_tag_intent_ids.shape[0])]
            
            for i in range(out_tag_intent_ids.shape[0]):
                for j in range(out_tag_intent_ids.shape[1]):
                    if out_tag_intent_ids[i, j] != self.pad_token_label_id:
                        out_tag_intent_list[i].append(intent_token_map[out_tag_intent_ids[i][j]])
                        tag_intent_preds_list[i].append(intent_token_map[tag_intent_preds[i][j]])
                        
        total_result = compute_metrics_multi_intent(intent_preds,
                                       out_intent_label_ids,
                                       slot_preds_list,
                                       out_slot_label_list,
                                       intent_token_preds_list,
                                       out_intent_token_list,
                                       tag_intent_preds_list,
                                       out_tag_intent_list)
        results.update(total_result)

        logger.info("***** Eval results *****")
        for key in sorted(results.keys()):
            logger.info("  %s_%s = %s", mode, key, str(results[key]))

        return results

    def save_model(self):
        # Save model checkpoint (Overwrite)
        if not os.path.exists(self.args.model_dir):
            os.makedirs(self.args.model_dir)
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        model_to_save.save_pretrained(self.args.model_dir)

        # Save training arguments together with the trained model
        torch.save(self.args, os.path.join(self.args.model_dir, 'training_args.bin'))
        logger.info("Saving model checkpoint to %s", self.args.model_dir)

    def load_model(self):
        # Check whether model exists
        if not os.path.exists(self.args.model_dir):
            raise Exception("Model doesn't exists! Train first!")

        try:
            self.model = self.model_class.from_pretrained(self.args.model_dir,
                                                          args=self.args,
                                                          intent_label_lst=self.intent_label_lst,
                                                          slot_label_lst=self.slot_label_lst)
            self.model.to(self.device)
            logger.info("***** Model Loaded *****")
        except:
            raise Exception("Some model files might be missing...")

    def build_label_datset(self, intent_label_lst):
        cls_token = self.tokenizer.cls_token
        sep_token = self.tokenizer.sep_token
        unk_token = self.tokenizer.unk_token
        pad_token_id = self.tokenizer.pad_token_id

        input_ids_lst = []
        attention_mask_lst = []
        token_type_ids_lst = []
        for (ex_index, intent_label) in enumerate(intent_label_lst):
            word_tokens = self.tokenizer.tokenize(intent_label)
            if not word_tokens:
                word_tokens = [unk_token]  # For handling the bad-encoded word
            tokens = word_tokens
            slot_labels_ids = [self.pad_token_label_id] * len(word_tokens)

            # Account for [CLS] and [SEP]
            special_tokens_count = 2
            if len(tokens) > self.args.max_seq_len - special_tokens_count:
                tokens = tokens[:(self.args.max_seq_len - special_tokens_count)]
                slot_labels_ids = slot_labels_ids[:(self.args.max_seq_len - special_tokens_count)]

            # Add [SEP] token
            tokens += [sep_token]
            slot_labels_ids += [self.pad_token_label_id]
            token_type_ids = [0] * len(tokens)

            # Add [CLS] token
            tokens = [cls_token] + tokens
            slot_labels_ids = [self.pad_token_label_id] + slot_labels_ids
            token_type_ids = [0] + token_type_ids

            input_ids = self.tokenizer.convert_tokens_to_ids(tokens)

            # The mask has 1 for real tokens and 0 for padding tokens. Only real
            # tokens are attended to.
            attention_mask = [1 if True else 0] * len(input_ids)

            # Zero-pad up to the sequence length.
            padding_length = self.args.max_seq_len - len(input_ids)
            input_ids = input_ids + ([pad_token_id] * padding_length)
            attention_mask = attention_mask + ([0 if True else 1] * padding_length)
            token_type_ids = token_type_ids + ([0] * padding_length)
            slot_labels_ids = slot_labels_ids + ([self.pad_token_label_id] * padding_length)

            assert len(input_ids) == self.args.max_seq_len, "Error with input length {} vs {}".format(len(input_ids), self.args.max_seq_len)
            assert len(attention_mask) == self.args.max_seq_len, "Error with attention mask length {} vs {}".format(
                len(attention_mask), self.args.max_seq_len)
            assert len(token_type_ids) == self.args.max_seq_len, "Error with token type length {} vs {}".format(
                len(token_type_ids), self.args.max_seq_len)
            assert len(slot_labels_ids) == self.args.max_seq_len, "Error with slot labels length {} vs {}".format(
                len(slot_labels_ids), self.args.max_seq_len)

            input_ids_lst.append(input_ids)
            attention_mask_lst.append(attention_mask)
            token_type_ids_lst.append(token_type_ids)

        return [torch.tensor(input_ids_lst, dtype=torch.long), torch.tensor(attention_mask_lst, dtype=torch.long), \
            torch.tensor(token_type_ids_lst, dtype=torch.long)]