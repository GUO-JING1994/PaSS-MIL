"""DTFD-MIL baseline adapter retained for the paper benchmark protocol.

The implementation was adapted in the supplied 2DMamba baseline collection.
Review the applicable upstream terms in ``third_party/LICENSES.md``.
"""

import torch
import torch.nn as nn

import torch.nn.functional as F
from models.aggregation.abmil_head import ABMILHead, logits_to_mil_tuple

class Attention2(nn.Module):
    def __init__(self, L=512, D=128, K=1):
        super(Attention2, self).__init__()

        self.L = L
        self.D = D
        self.K = K

        self.attention = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh(),
            nn.Linear(self.D, self.K)
        )

    def forward(self, x, isNorm=True):
        ## x: N x L
        A = self.attention(x)  ## N x K
        A = torch.transpose(A, 1, 0)  # KxN
        if isNorm:
            A = F.softmax(A, dim=1)  # softmax over N
        return A  ### K x N


class Attention_Gated(nn.Module):
    def __init__(self, L=512, D=128, K=1):
        super(Attention_Gated, self).__init__()

        self.L = L
        self.D = D
        self.K = K

        self.attention_V = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh()
        )

        self.attention_U = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Sigmoid()
        )

        self.attention_weights = nn.Linear(self.D, self.K)

    def forward(self, x, isNorm=True):
        ## x: N x L
        A_V = self.attention_V(x)  # NxD
        A_U = self.attention_U(x)  # NxD
        A = self.attention_weights(A_V * A_U) # NxK
        A = torch.transpose(A, 1, 0)  # KxN

        if isNorm:
            A = F.softmax(A, dim=1)  # softmax over N

        return A  ### K x N


class Attention_with_Classifier(nn.Module):
    def __init__(self, L=512, D=128, K=1, num_cls=2, droprate=0, survival=False):
        super(Attention_with_Classifier, self).__init__()
        self.attention = Attention_Gated(L, D, K)
        self.classifier = Classifier_1fc(L, num_cls, droprate)
        self.survival = survival
    def forward(self, x): ## x: N x L
        AA = self.attention(x)  ## K x N
        afeat = torch.mm(AA, x) ## K x L
        pred = self.classifier(afeat) ## K x num_cls
        if self.survival:
            Y_hat = torch.topk(pred, 1, dim = 1)[1]
            hazards = torch.sigmoid(pred)
            S = torch.cumprod(1 - hazards, dim=1)
            return hazards, S, Y_hat, None, None
        return pred


class Classifier_1fc(nn.Module):
    def __init__(self, n_channels, n_classes, droprate=0.0, survival=False):
        super(Classifier_1fc, self).__init__()
        self.fc = nn.Linear(n_channels, n_classes)
        self.droprate = droprate
        if self.droprate != 0.0:
            self.dropout = torch.nn.Dropout(p=self.droprate)
        self.survival = survival
    def forward(self, x):

        if self.droprate != 0.0:
            x = self.dropout(x)
        x = self.fc(x)
        if self.survival:
            Y_hat = torch.topk(x, 1, dim = 1)[1]
            hazards = torch.sigmoid(x)
            S = torch.cumprod(1 - hazards, dim=1)
            return hazards, S, Y_hat, None, None
        return x


class residual_block(nn.Module):
    def __init__(self, nChn=512):
        super(residual_block, self).__init__()
        self.block = nn.Sequential(
                nn.Linear(nChn, nChn, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(nChn, nChn, bias=False),
                nn.ReLU(inplace=True),
            )
    def forward(self, x):
        tt = self.block(x)
        x = x + tt
        return x


class DimReduction(nn.Module):
    def __init__(self, n_channels, m_dim=512, numLayer_Res=0):
        super(DimReduction, self).__init__()
        self.fc1 = nn.Linear(n_channels, m_dim, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.numRes = numLayer_Res

        self.resBlocks = []
        for ii in range(numLayer_Res):
            self.resBlocks.append(residual_block(m_dim))
        self.resBlocks = nn.Sequential(*self.resBlocks)

    def forward(self, x):

        x = self.fc1(x)
        x = self.relu1(x)

        if self.numRes > 0:
            x = self.resBlocks(x)

        return x


class DTFD_ABMIL(nn.Module):
    """DTFD dim-reduction backbone with the shared ABMIL bag head."""

    def __init__(
        self,
        in_dim: int,
        num_cls: int,
        dropout: float = 0.0,
        m_dim: int = 512,
        num_res: int = 1,
        survival: bool = False,
    ) -> None:
        super().__init__()
        self.dim_reduction = DimReduction(in_dim, m_dim=m_dim, numLayer_Res=num_res)
        self.abmil_head = ABMILHead(
            input_dim=m_dim,
            num_classes=num_cls,
            attn_dim=128,
            gated=False,
            classifier_dropout=dropout if dropout else 0.0,
        )
        self.classifier = self.abmil_head.classifier
        self.survival = survival

    def forward(self, x):
        if x.dim() == 3 and x.size(0) == 1:
            x = x.squeeze(0)
        features = self.dim_reduction(x)
        logits, attention, pooled, raw_attention = self.abmil_head(features)
        return logits_to_mil_tuple(
            logits,
            attention=attention,
            features=features,
            pooled_feature=pooled,
            survival=self.survival,
            extra={"raw_attention": raw_attention},
        )
