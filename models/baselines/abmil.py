"""AttentionDeepMIL reference-baseline adapter.

Source: https://github.com/AMLab-Amsterdam/AttentionDeepMIL
Paper: https://arxiv.org/pdf/1802.04712.pdf
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from models.aggregation.abmil_head import ABMILHead, logits_to_mil_tuple

def initialize_weights(module):
    for m in module.modules():
        if isinstance(m,nn.Linear):
            # ref from clam
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m,nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

class DAttention(nn.Module):
    def __init__(self, in_dim, n_classes, dropout, act, survival = False):
        super(DAttention, self).__init__()
        self.L = 512
        self.D = 128
        self.K = 1
        self.feature = [nn.Linear(in_dim, 512)]
        self.survival = survival

        if act.lower() == 'gelu':
            self.feature += [nn.GELU()]
        else:
            self.feature += [nn.ReLU()]

        if dropout:
            self.feature += [nn.Dropout(0.25)]

        self.feature = nn.Sequential(*self.feature)

        self.abmil_head = ABMILHead(
            input_dim=self.L,
            num_classes=n_classes,
            attn_dim=self.D,
            num_heads=self.K,
            gated=False,
            classifier_dropout=0.0,
        )
        self.attention = self.abmil_head.aggregator
        self.classifier = self.abmil_head.classifier


        # self.apply(initialize_weights)


    def forward(self, x):
        feature = self.feature(x)
        if feature.dim() == 3 and feature.size(0) == 1:
            feature = feature.squeeze(0)
        logits, attention, pooled, raw_attention = self.abmil_head(feature)
        return logits_to_mil_tuple(
            logits,
            attention=attention,
            features=feature,
            pooled_feature=pooled,
            survival=self.survival,
            extra={"raw_attention": raw_attention},
        )

    def relocate(self):
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature = self.feature.to(device)
        self.abmil_head = self.abmil_head.to(device)



class GatedAttention(nn.Module):
    def __init__(self, in_dim, n_classes, dropout, act, survival = False):
        super(GatedAttention, self).__init__()
        self.L = 512
        self.D = 128
        self.K = 1
        self.feature = [nn.Linear(in_dim, 512)]
        self.survival = survival
        if act.lower() == 'gelu':
            self.feature += [nn.GELU()]
        else:
            self.feature += [nn.ReLU()]

        if dropout:
            self.feature += [nn.Dropout(0.25)]

        self.feature = nn.Sequential(*self.feature)

        self.abmil_head = ABMILHead(
            input_dim=self.L,
            num_classes=n_classes,
            attn_dim=self.D,
            num_heads=self.K,
            gated=True,
            classifier_dropout=0.0,
        )
        self.attention_V = self.abmil_head.aggregator.attention_v
        self.attention_U = self.abmil_head.aggregator.attention_u
        self.attention_weights = self.abmil_head.aggregator.attention_weights
        self.classifier = self.abmil_head.classifier

    def forward(self, x):
        feature = self.feature(x)
        if feature.dim() == 3 and feature.size(0) == 1:
            feature = feature.squeeze(0)
        logits, attention, pooled, raw_attention = self.abmil_head(feature)
        return logits_to_mil_tuple(
            logits,
            attention=attention,
            features=feature,
            pooled_feature=pooled,
            survival=self.survival,
            extra={"raw_attention": raw_attention},
        )





if __name__ == '__main__':
    seed_value = 42
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    model = DAttention(1024, 2, dropout=False, act='relu')
