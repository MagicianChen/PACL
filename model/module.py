import torch.nn as nn
import torch


class IntentClassifier(nn.Module):
    def __init__(self, input_dim, num_intent_labels, dropout_rate=0.):
        super(IntentClassifier, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(input_dim, num_intent_labels)

    def forward(self, x):
        x = self.dropout(x)
        return self.linear(x)


class MultiIntentClassifier(nn.Module):
    def __init__(self, input_dim, num_intent_labels, dropout_rate=0.):
        super(MultiIntentClassifier, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(input_dim, num_intent_labels)
        self.sigmoid = nn.Sigmoid()
        self.reset_params()

    def forward(self, x):
        x = self.dropout(x)
        x = self.linear(x)
        return self.sigmoid(x)
    
    def reset_params(self):
        self.linear.reset_parameters()


class ThresholdClassifier(nn.Module):
    def __init__(self, input_dim, num_intent_labels, dropout_rate=0.):
        super(ThresholdClassifier, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear1 = nn.Linear(num_intent_labels, num_intent_labels)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(input_dim, num_intent_labels)
        self.sigmoid = nn.Sigmoid()
        # self.reset_params()

    def forward(self, x, y):
        # x = self.dropout(x)
        x = self.linear1(x)
        y = self.linear2(self.dropout(y))
        return self.sigmoid(x + y)

    def reset_params(self):
        nn.init.uniform_(self.linear1.weight)
        nn.init.uniform_(self.linear1.bias)
        nn.init.uniform_(self.linear2.weight)
        nn.init.uniform_(self.linear2.bias)


class SlotClassifier(nn.Module):
    def __init__(self, input_dim, num_slot_labels, dropout_rate=0.2):
        super(SlotClassifier, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        # self.linear1 = nn.Linear(input_dim, num_slot_labels * 2)
        # self.linear2 = nn.Linear(num_slot_labels * 2, num_slot_labels)
        self.activation = nn.ReLU()
        self.linear = nn.Linear(input_dim, num_slot_labels)
        # self.reset_params()

    def forward(self, x):
        x = self.dropout(x)
        return self.linear(x)
        # return self.linear2(self.activation(self.linear1(x)))
    
    def reset_params(self):
        self.linear.reset_parameters()
        # nn.init.uniform_(self.linear.weight)
        # nn.init.uniform_(self.linear.bias)


class Intent_Compress_Layer(nn.Module):
    def __init__(self, input_dim, num_slot_labels, dropout_rate=0.1):
        super(Intent_Compress_Layer, self).__init__()
        self.input_dim = input_dim
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(input_dim * 2, input_dim)

        # self.reset_params()

    def forward(self, input_tensor):
        output = self.linear(self.dropout(input_tensor))

        return output
        # return self.linear2(self.activation(self.linear1(x)))

    def reset_params(self):
        # self.linear.reset_parameters()
        nn.init.uniform_(self.linear.weight)
        nn.init.uniform_(self.linear.bias)

class Slot_Compress_Layer(nn.Module):
    def __init__(self, input_dim, num_slot_labels, dropout_rate=0.1):
        super(Slot_Compress_Layer, self).__init__()
        self.input_dim = input_dim
        self.linear = nn.Linear(input_dim * 2, input_dim)
        self.linear2 = nn.Linear(input_dim, input_dim)
        self.att_layer = nn.MultiheadAttention(input_dim, 1, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.activation = nn.ReLU()
        self.NormLayer = nn.BatchNorm2d(input_dim, eps=1e-05, momentum=0.1)

        # self.reset_params()

    def forward(self, input_tensor):
        output = self.linear(self.dropout(input_tensor))
        # output = self.linear2(output)


        # input_tensor = self.linear(input_tensor)
        # if len(input_tensor.shape) != 3:
        #     input_tensor = input_tensor.unsqueeze(1)
        # output, _ = self.att_layer(input_tensor, input_tensor, input_tensor)

        return output
        # return self.linear2(self.activation(self.linear1(x)))

    def reset_params(self):
        # self.linear.reset_parameters()
        nn.init.uniform_(self.linear.weight)
        nn.init.uniform_(self.linear.bias)


class IntentTokenClassifier(nn.Module):
    def __init__(self, input_dim, num_intent_labels, dropout_rate=0.):
        super(IntentTokenClassifier, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(input_dim, num_intent_labels)



    def forward(self, x):
        x = self.dropout(x)
        return self.linear(x)

class TagIntentClassifier(nn.Module):
    def __init__(self, input_dim, num_intent_labels, dropout_rate=0.):
        super(TagIntentClassifier, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(input_dim, num_intent_labels)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        x = self.dropout(x)
        return self.softmax(self.linear(x))
        # return self.softmax(self.linear(x))


class IntentSlotClassifier(nn.Module):
    def __init__(self, input_dim, num_slot_labels, dropout_rate=0.2):
        super(IntentSlotClassifier, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        # self.linear1 = nn.Linear(input_dim, num_slot_labels * 2)
        # self.linear2 = nn.Linear(num_slot_labels * 2, num_slot_labels)
        self.activation = nn.ReLU()
        self.linear = nn.Linear(input_dim, num_slot_labels)
        # self.reset_params()

    def forward(self, x):
        x = self.dropout(x)
        return self.linear(x)
        # return self.linear2(self.activation(self.linear1(x)))

    def reset_params(self):
        nn.init.uniform_(self.linear.weight)
        nn.init.uniform_(self.linear.bias)
