"""Contrastive cross-encoder for title-article grounding, trained from scratch.

Motivation. A binary cross-entropy cross-encoder overfits badly here (11.5k rows,
90/10 prior): it learns the prior, not the alignment. Every framing that worked in
this project was RELATIVE - the pairwise discriminator reached 0.975 AUC by asking
"which of these two titles fits?" instead of "does this title fit?".

This model makes that framing the training objective. For each article we score the
true headline against K hard negatives produced by the measured corruption operators
(entity swap, foreign headline, negation edit) plus in-batch headlines from other
articles, and optimise a softmax over the K+1 candidates (InfoNCE). The article is
encoded ONCE per group, so a K-way comparison costs barely more than one pair.

Embeddings are initialised from PPMI+SVD vectors fit on the competition corpus only
- no pretrained weights - and fine-tuned. Compliant with competition rule 4.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class CrossEncoder(nn.Module):
    def __init__(self, V, dim=200, hid=192, emb_init=None, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, dim, padding_idx=0)
        if emb_init is not None:
            self.emb.weight.data.copy_(torch.tensor(emb_init, dtype=torch.float32))
        self.drop = nn.Dropout(drop)
        self.rnn_t = nn.GRU(dim, hid, batch_first=True, bidirectional=True)
        self.rnn_c = nn.GRU(dim, hid, batch_first=True, bidirectional=True)
        d = hid * 2
        self.proj = nn.Sequential(nn.Linear(d * 4, d), nn.ReLU(), nn.Dropout(drop))
        self.comp = nn.GRU(d, hid, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(d * 2, 256), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(64, 1))

    def encode_content(self, c):
        h, _ = self.rnn_c(self.drop(self.emb(c)))
        return h

    @staticmethod
    def _pool(h, m):
        mm = m.unsqueeze(-1).float()
        avg = (h * mm).sum(1) / mm.sum(1).clamp(min=1e-6)
        mx = h.masked_fill(~m.unsqueeze(-1), -1e4).max(1).values
        return torch.cat([avg, mx], -1)

    def score(self, t, hc, cm):
        # t: [B,Lt]  hc: [B,Lc,D] already-encoded article  cm: [B,Lc] mask
        tm = t != 0
        ht, _ = self.rnn_t(self.drop(self.emb(t)))
        att = torch.bmm(ht, hc.transpose(1, 2))
        att = att.masked_fill(~cm.unsqueeze(1), -1e4)
        at = torch.bmm(F.softmax(att, -1), hc)           # title aligned onto article
        v = self.proj(torch.cat([ht, at, ht - at, ht * at], -1))
        v, _ = self.comp(v)
        return self.head(self._pool(v, tm)).squeeze(-1)

    def forward(self, t, c):
        cm = c != 0
        return self.score(t, self.encode_content(c), cm)

    def forward_group(self, T, c):
        # T: [B,K,Lt] candidate titles, c: [B,Lc] shared article
        B, K, Lt = T.shape
        cm = c != 0
        hc = self.encode_content(c)                       # encode article ONCE
        hc = hc.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, hc.size(1), hc.size(2))
        cmk = cm.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
        return self.score(T.reshape(B * K, Lt), hc, cmk).view(B, K)
