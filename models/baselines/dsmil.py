"""DSMIL baseline adapter retained for the paper benchmark protocol.

The implementation was adapted in the supplied 2DMamba baseline collection.
Review the applicable upstream terms in ``third_party/LICENSES.md``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.aggregation.abmil_head import ABMILHead, logits_to_mil_tuple

class FCLayer(nn.Module):
    def __init__(self, in_size, out_size=1):
        super(FCLayer, self).__init__()
        self.fc = nn.Sequential(nn.Linear(in_size, out_size))
    def forward(self, feats):
        x = self.fc(feats)
        return feats, x

class IClassifier(nn.Module):
    def __init__(self, feature_extractor, feature_size, output_class):
        super(IClassifier, self).__init__()

        self.feature_extractor = feature_extractor
        self.fc = nn.Linear(feature_size, output_class)

    def forward(self, x):
        feats = self.feature_extractor(x) # N x K
        c = self.fc(feats.view(feats.shape[0], -1)) # N x C
        return feats.view(feats.shape[0], -1), c

class BClassifier(nn.Module):
    def __init__(self, input_size, output_class, dropout_v=0.0, nonlinear=True, passing_v=True): # K, L, N
        super(BClassifier, self).__init__()
        if nonlinear:
            self.q = nn.Sequential(nn.Linear(input_size, 128), nn.ReLU(), nn.Linear(128, 128), nn.Tanh())
        else:
            self.q = nn.Linear(input_size, 128)
        if passing_v:
            self.v = nn.Sequential(
                nn.Dropout(dropout_v),
                nn.Linear(input_size, input_size),
                nn.ReLU()
            )
        else:
            self.v = nn.Identity()

        ### 1D convolutional layer that can handle multiple class (including binary)
        self.fcc = nn.Conv1d(output_class, output_class, kernel_size=input_size)

    def forward(self, feats, c): # N x K, N x C
        device = feats.device
        V = self.v(feats) # N x V, unsorted
        Q = self.q(feats).view(feats.shape[0], -1) # N x Q, unsorted

        # handle multiple classes without for loop
        _, m_indices = torch.sort(c, 0, descending=True) # sort class scores along the instance dimension, m_indices in shape N x C
        m_feats = torch.index_select(feats, dim=0, index=m_indices[0, :]) # select critical instances, m_feats in shape C x K
        q_max = self.q(m_feats) # compute queries of critical instances, q_max in shape C x Q
        A = torch.mm(Q, q_max.transpose(0, 1)) # compute inner product of Q to each entry of q_max, A in shape N x C, each column contains unnormalized attention scores
        A = F.softmax( A / torch.sqrt(torch.tensor(Q.shape[1], dtype=torch.float32, device=device)), 0) # normalize attention scores, A in shape N x C,
        B = torch.mm(A.transpose(0, 1), V) # compute bag representation, B in shape C x V

        B = B.view(1, B.shape[0], B.shape[1]) # 1 x C x V
        C = self.fcc(B) # 1 x C x 1
        C = C.view(1, -1)
        return C, A, B

class MILNet(nn.Module):
    def __init__(self, in_size, num_class, dropout):
        super(MILNet, self).__init__()
        self.i_classifier = FCLayer(in_size, out_size=num_class)
        self.b_classifier = BClassifier(input_size=in_size, output_class=num_class, dropout_v=dropout)

    def forward(self, x):
        feats, classes = self.i_classifier(x)
        logits, _, _ = self.b_classifier(feats, classes)
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        return logits, Y_prob, Y_hat, None, {}


class DSMIL_ABMIL(nn.Module):
    """DSMIL instance branch with the shared ABMIL bag head.

    DSMIL's original bag classifier is an aggregation head, so for fair-head
    benchmarks we keep only the instance feature branch before ABMIL.
    """

    def __init__(
        self,
        in_size: int,
        num_class: int,
        dropout: float = 0.0,
        embed_dim: int = 512,
        survival: bool = False,
    ) -> None:
        super().__init__()
        feature_extractor = [nn.Linear(in_size, embed_dim), nn.ReLU()]
        if dropout and float(dropout) > 0:
            feature_extractor.append(nn.Dropout(float(dropout)))
        self.i_classifier = IClassifier(nn.Sequential(*feature_extractor), embed_dim, num_class)
        self.instance_merge = nn.Sequential(
            nn.Linear(embed_dim + num_class, embed_dim),
            nn.ReLU(),
        )
        self.abmil_head = ABMILHead(
            input_dim=embed_dim,
            num_classes=num_class,
            attn_dim=128,
            gated=False,
            classifier_dropout=dropout if dropout else 0.0,
        )
        self.classifier = self.abmil_head.classifier
        self.survival = survival

    def forward(self, x):
        if x.dim() == 3 and x.size(0) == 1:
            x = x.squeeze(0)
        feats, instance_logits = self.i_classifier(x)
        features = self.instance_merge(torch.cat([feats, instance_logits], dim=1))
        logits, attention, pooled, raw_attention = self.abmil_head(features)
        return logits_to_mil_tuple(
            logits,
            attention=attention,
            features=features,
            pooled_feature=pooled,
            survival=self.survival,
            extra={"instance_logits": instance_logits, "raw_attention": raw_attention},
        )
