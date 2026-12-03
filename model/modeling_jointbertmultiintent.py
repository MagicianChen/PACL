import torch
import torch.nn as nn
from transformers import BertPreTrainedModel, BertModel, BertConfig
from torchcrf import CRF
from .module import *
import logging
import torch.nn.functional as F

logger = logging.getLogger()


class JointBERTMultiIntent(BertPreTrainedModel):
    # multi_intent: 1,
    # intent_seq: 1,
    # tag_intent: 1,
    # bi_tag: 1,
    # cls_token_cat: 1,
    # intent_attn: 1,
    # num_mask: 4
    def __init__(self, config, args, intent_label_lst, slot_label_lst):
        super().__init__(config)
        self.args = args
        self.num_intent_labels = len(intent_label_lst)
        self.num_slot_labels = len(slot_label_lst)
        # load pretrain bert
        self.bert = BertModel(config=config)

        self.intent_compress_layer = Intent_Compress_Layer(config.hidden_size, self.num_slot_labels)
        self.slot_compress_layer = Slot_Compress_Layer(config.hidden_size, self.num_slot_labels)
        self.slot_compress_classifier = SlotClassifier(config.hidden_size, self.num_slot_labels, args.dropout_rate)

        # self.intent_classifier = IntentClassifier(config.hidden_size, self.num_intent_labels, args.dropout_rate)
        self.intent_slot_att = nn.MultiheadAttention(config.hidden_size, 1, batch_first=True)
        self.multi_intent_classifier = MultiIntentClassifier(config.hidden_size, self.num_intent_labels,
                                                             args.dropout_rate)
        self.slot_classifier = SlotClassifier(config.hidden_size, self.num_slot_labels, args.dropout_rate)
        if args.intent_seq:
            self.intent_token_classifier = IntentTokenClassifier(config.hidden_size, self.num_intent_labels,
                                                                 args.dropout_rate)

        if args.tag_intent:
            if args.cls_token_cat:
                self.tag_intent_classifier = TagIntentClassifier(2 * config.hidden_size, self.num_intent_labels,
                                                                 args.dropout_rate)
            else:
                self.tag_intent_classifier = TagIntentClassifier(config.hidden_size, self.num_intent_labels,
                                                                 args.dropout_rate)

        if args.use_crf:
            self.crf = CRF(num_tags=self.num_slot_labels, batch_first=True)

    def forward(self,
                input_ids,
                attention_mask,
                token_type_ids,
                intent_label_ids=None,
                slot_labels_ids=None,
                intent_token_ids=None,
                B_tag_mask=None,
                BI_tag_mask=None,
                tag_intent_label=None,
                origin_logits=None):
        """
            Args: B: batch_size; L: sequence length; I: the number of intents; M: number of mask; D: the output dim of Bert
            input_ids: B * L
            token_type_ids: B * L
            token_type_ids: B * L
            intent_label_ids: B * I
            slot_labels_ids: B * L
            intent_token_ids: B * L
            B_tag_mask: B * M * L
            BI_tag_mask: B * M * L
            tag_intent_label: B * M
        """
        # input_ids:  torch.Size([32, 50])
        # attention_mask:  torch.Size([32, 50])
        # token_type_ids:  torch.Size([32, 50])
        # intent_label_ids:  torch.Size([32, 10])
        # slot_labels_ids:  torch.Size([32, 50])
        # intent_token_ids:  torch.Size([32, 50])
        # B_tag_mask:  torch.Size([32, 4, 50])
        # BI_tag_mask:  torch.Size([32, 4, 50])
        # tag_intent_label:  torch.Size([32, 4])

        # (len_seq, batch_size, hidden_dim), (batch_size, hidden_dim)
        
        # print('intput:{}'.format(input_ids))
        # print('attention_mask:{}'.format(attention_mask))
        # print(input_ids.shape, attention_mask.shape)
        
        outputs = self.bert(input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids, return_dict=False)  # sequence_output, pooled_output, (hidden_states), (attentions)
        
        # print(outputs)
        # B * L * D
        sequence_output = outputs[0]
        # B * D
        pooled_output = outputs[1]  # [CLS]
        if intent_label_ids is None and slot_labels_ids is None:
            return pooled_output

        total_loss = 0

        # ==================================== 1. Intent Softmax ========================================
        # (batch_size, num_intents)
        intent_logits = self.multi_intent_classifier(pooled_output)
        intent_logits_cpu = intent_logits.data.cpu().numpy()

        if intent_label_ids is not None:
            if self.num_intent_labels == 1:
                intent_loss_fct = nn.MSELoss()
                intent_loss = intent_loss_fct(intent_logits.view(-1), intent_label_ids.view(-1, self.num_intent_labels))
            else:
                # intent_loss_fct = nn.CrossEntropyLoss()
                # default reduction is mean
                intent_loss_fct = nn.BCELoss()
                intent_loss = intent_loss_fct(intent_logits.view(-1, self.num_intent_labels) + 1e-10,
                                              intent_label_ids.view(-1, self.num_intent_labels))
            total_loss += intent_loss

        if intent_label_ids.type() != torch.cuda.FloatTensor:
            intent_label_ids = intent_label_ids.type(torch.cuda.FloatTensor)

        # ==================================== 2. Slot Softmax ========================================
        # (batch_size, seq_len, num_slots)
        slot_logits = self.slot_classifier(sequence_output)

        if slot_labels_ids is not None:
            if self.args.sub_task != "pretrain":
                if self.args.use_crf:
                    slot_loss = self.crf(slot_logits, slot_labels_ids, mask=attention_mask.byte(), reduction='mean')
                    slot_loss = -1 * slot_loss  # negative log-likelihood
                else:
                    slot_loss_fct = nn.CrossEntropyLoss(ignore_index=self.args.ignore_index)
                    # Only keep active parts of the loss
                    if attention_mask is not None:
                        try:
                            active_loss = attention_mask.view(-1) == 1
                            attention_mask_cpu = attention_mask.data.cpu().numpy()
                            active_loss_cpu = active_loss.data.cpu().numpy()
                            active_logits = slot_logits.view(-1, self.num_slot_labels)[active_loss]
                            active_labels = slot_labels_ids.view(-1)[active_loss]
                            slot_loss = slot_loss_fct(active_logits, active_labels)
                        except:
                            print('intent_logits: ', intent_logits_cpu)
                            print('attention_mask: ', attention_mask_cpu)
                            print('active_loss: ', active_loss_cpu)
                            logger.info('intent_logits: ', intent_logits_cpu)
                            logger.info('attention_mask: ', attention_mask_cpu)
                            logger.info('active_loss: ', active_loss_cpu)
                    else:
                        slot_loss = slot_loss_fct(slot_logits.view(-1, self.num_slot_labels), slot_labels_ids.view(-1))

                total_loss += self.args.slot_loss_coef * slot_loss

        # ==================================== 3. Slot_intent Attention ========================================
        if self.args.intent_slot_att:
            intent_slot_hidden_state, _ = self.intent_slot_att(pooled_output.unsqueeze(1), sequence_output[:, 1:, :], sequence_output[:, 1:, :])
            intent_slot_hidden_state = intent_slot_hidden_state.squeeze(1)

            # att_weight = [F.cosine_similarity(pooled_output[i].unsqueeze(0).repeat(torch.sum(slot_labels_ids[i][1:] > 0),1),
            #             sequence_output[i][1:, :][slot_labels_ids[i][1:] > 0], dim=-1) for i in range(sequence_output.shape[0])]
            # intent_slot_hidden_state = torch.stack([torch.sum(att_weight[i].unsqueeze(-1) *
            #                         sequence_output[i][1:,:][slot_labels_ids[i][1:] > 0], dim=0) for i in range(len(att_weight))])

            if origin_logits is not None:
                # hidden_state = torch.mean(torch.stack((torch.cat((pooled_output.unsqueeze(1), origin_logits[:, 1:, :].detach()), dim=1) ,
                #                torch.cat((intent_slot_hidden_state.unsqueeze(1), pooled_output.unsqueeze(1).repeat(1, sequence_output.shape[1] - 1, 1)), dim=1))), dim=0)
                hidden_state = torch.cat((torch.cat((pooled_output.unsqueeze(1), origin_logits[:, 1:, :]), dim=1), torch.cat((intent_slot_hidden_state.unsqueeze(1),
                                pooled_output.unsqueeze(1).repeat(1, sequence_output.shape[1] - 1, 1)), dim=1)), dim=-1)
            else:
                # hidden_state = torch.mean(torch.stack((sequence_output.detach(),torch.cat((intent_slot_hidden_state.unsqueeze(1),
                #                         pooled_output.unsqueeze(1).repeat(1, sequence_output.shape[1]-1, 1)), dim=1))), dim=0)
                hidden_state = torch.cat((sequence_output, torch.cat((intent_slot_hidden_state.unsqueeze(1),
                                        pooled_output.unsqueeze(1).repeat(1, sequence_output.shape[1]-1, 1)), dim=1)), dim=-1)

            intent_hidden_state = self.intent_compress_layer(hidden_state[:, 0, :].detach())
            slot_hidden_state = self.slot_compress_layer(hidden_state.detach())
            # hidden_state = self.compress_layer(hidden_state)
            hidden_state = torch.cat((self.intent_compress_layer(hidden_state[:, 0, :]).unsqueeze(1),
                                      self.slot_compress_layer(hidden_state[:, 1:, :])), dim=1)
            # hidden_state = torch.cat((intent_hidden_state.unsqueeze(1), slot_hidden_state[:, 1:, :]), dim=1)

            # intent_hidden_state = hidden_state[:, 0, :].detach()
            # slot_hidden_state = hidden_state.detach()

            for p in self.multi_intent_classifier.parameters():
                p.requires_grad = False
            intent_slot_logits1 = self.multi_intent_classifier(intent_hidden_state)

            if intent_label_ids is not None:
                if self.num_intent_labels == 1:
                    intent_loss_fct = nn.MSELoss()
                    intent_slot_loss1 = intent_loss_fct(intent_slot_logits1.view(-1),
                                                  intent_label_ids.view(-1, self.num_intent_labels))
                else:
                    # intent_loss_fct = nn.CrossEntropyLoss()
                    # default reduction is mean
                    intent_loss_fct = nn.BCELoss()
                    intent_slot_loss1 = intent_loss_fct(intent_slot_logits1.view(-1, self.num_intent_labels) + 1e-10,
                                                  intent_label_ids.view(-1, self.num_intent_labels))

                for p in self.multi_intent_classifier.parameters():
                    p.requires_grad = True
                # Question: do we need to add weight here
                # total_loss +=  intent_slot_loss1

            with torch.no_grad():
                intent_slot_logits2 = self.slot_classifier(slot_hidden_state[:, 1: ,:])


                # if slot_labels_ids is not None:
                #     if self.args.use_crf:
                #         intent_slot_loss2 = self.crf(intent_slot_logits2, slot_labels_ids, mask=attention_mask.byte(), reduction='mean')
                #         intent_slot_loss2 = -1 * intent_slot_loss2  # negative log-likelihood
                #     else:
                #         slot_loss_fct = nn.CrossEntropyLoss(ignore_index=self.args.ignore_index)
                #         # Only keep active parts of the loss
                #         if attention_mask is not None:
                #             active_loss = attention_mask[:, 1:].contiguous().view(-1) == 1
                #             attention_mask_cpu = attention_mask.data.cpu().numpy()
                #             active_loss_cpu = active_loss.data.cpu().numpy()
                #             active_logits = intent_slot_logits2.view(-1, self.num_slot_labels)[active_loss]
                #             active_labels = slot_labels_ids[:, 1:].contiguous().view(-1)[active_loss]
                #             intent_slot_loss2 = slot_loss_fct(active_logits, active_labels)
                #         else:
                #             intent_slot_loss2 = slot_loss_fct(intent_slot_logits2.view(-1, self.num_slot_labels), slot_labels_ids.view(-1))

                # total_loss += intent_slot_loss2

        # ==================================== 3. Intent Token Softmax ========================================
        intent_token_loss = 0.0
        if self.args.intent_seq:
            # (batch_size, seq_len, num_intents)
            intent_token_logits = self.intent_token_classifier(sequence_output)

            if intent_token_ids is not None:
                if self.args.use_crf:
                    intent_token_loss = self.crf(intent_token_logits, intent_token_ids, mask=attention_mask.byte,
                                                 reduction='mean')
                    intent_token_loss = -1 * intent_token_loss
                else:
                    intent_token_loss_fct = nn.CrossEntropyLoss(ignore_index=self.args.ignore_index)
                    if attention_mask is not None:
                        active_intent_loss = attention_mask.view(-1) == 1
                        active_intent_logits = intent_token_logits.view(-1, self.num_intent_labels)[active_intent_loss]
                        active_intent_tokens = intent_token_ids.view(-1)[active_intent_loss]
                        intent_token_loss = intent_token_loss_fct(active_intent_logits, active_intent_tokens)
                    else:
                        intent_token_loss = intent_token_loss_fct(intent_token_logits.view(-1, self.num_intent_labels),
                                                                  intent_token_ids.view(-1))
                if self.args.sub_task != "pretrain":
                    total_loss += self.args.slot_loss_coef * intent_token_loss

        # convert the sequence_out to long
        if BI_tag_mask != None and BI_tag_mask.type() != torch.cuda.FloatTensor:
            BI_tag_mask = BI_tag_mask.type(torch.cuda.FloatTensor)

        if B_tag_mask != None and B_tag_mask.type() != torch.cuda.FloatTensor:
            B_tag_mask = B_tag_mask.type(torch.cuda.FloatTensor)

        tag_intent_loss = 0.0
        if self.args.tag_intent:
            # B * M * D
            if self.args.BI_tag:
                tag_intent_vec = torch.einsum('bml,bld->bmd', BI_tag_mask, sequence_output)
            else:
                tag_intent_vec = torch.einsum('bml,bld->bmd', B_tag_mask, sequence_output)

            if self.args.cls_token_cat:
                cls_token = pooled_output.unsqueeze(1)
                # B * M * D
                cls_token = cls_token.repeat(1, self.args.num_mask, 1)
                # B * M * 2D
                tag_intent_vec = torch.cat((cls_token, tag_intent_vec), dim=2)

            tag_intent_vec = tag_intent_vec.view(tag_intent_vec.size(0) * tag_intent_vec.size(1), -1)

            # after softmax
            tag_intent_logits = self.tag_intent_classifier(tag_intent_vec)

            if self.args.intent_attn:
                # (batch_size, num_intent) => (batch_size * num_mask, num_intent) sigmoid [0, 1]
                intent_probs = intent_logits.unsqueeze(1)
                intent_probs = intent_probs.repeat(1, self.args.num_mask, 1)
                intent_probs = intent_probs.view(intent_probs.size(0) * intent_probs.size(1), -1)
                # (batch_size * num_mask, num_intent)
                tag_intent_logits = tag_intent_logits * intent_probs
                tag_intent_logits = tag_intent_logits.div(tag_intent_logits.sum(dim=1, keepdim=True))

            # tag_intent_loss_fct = nn.CrossEntropyLoss(ignore_index=self.args.ignore_index)

            # tag_intent_loss = tag_intent_loss_fct(tag_intent_logits, tag_intent_label.view(-1))

            nll_fct = nn.NLLLoss(ignore_index=self.args.ignore_index)

            tag_intent_loss = nll_fct(torch.log(tag_intent_logits + 1e-10), tag_intent_label.view(-1))

            if self.args.sub_task != "pretrain":
                total_loss += self.args.tag_intent_coef * tag_intent_loss

        if self.args.intent_seq and self.args.tag_intent:
            outputs = ((intent_logits, slot_logits, intent_token_logits, tag_intent_logits),) + outputs # add hidden states and attention if they are here
        elif self.args.intent_seq:
            outputs = ((intent_logits, slot_logits, intent_token_logits),) + outputs
        elif self.args.tag_intent:
            outputs = ((intent_logits, slot_logits, tag_intent_logits),) + outputs
        else:
            outputs = ((intent_logits, slot_logits),) + outputs

        if self.args.intent_slot_att:
            outputs = outputs + ((intent_slot_logits1, intent_slot_logits2),) + (sequence_output, ) + (hidden_state, )
            outputs = ((total_loss, intent_slot_loss1, ),) + outputs
        else:
            outputs = outputs + (sequence_output,) + (pooled_output.unsqueeze(1),)
            outputs = (total_loss, ) + outputs
        return outputs  # (loss), logits, (hidden_states), (attentions) # Logits is a tuple of intent and slot logits
