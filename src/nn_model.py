"""ESIM-style cross-attention model, trained entirely from scratch on competition data.
Embeddings are initialised from PPMI+SVD vectors fit on the competition corpus only
(no pretrained weights, per competition rule 4)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, V, dim=200, hid=160, emb_init=None, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, dim, padding_idx=0)
        if emb_init is not None:
            self.emb.weight.data.copy_(torch.tensor(emb_init, dtype=torch.float32))
        self.drop = nn.Dropout(drop)
        self.rnn = nn.LSTM(dim, hid, batch_first=True, bidirectional=True)
        self.out = hid * 2

    def forward(self, x):
        e = self.drop(self.emb(x))
        h, _ = self.rnn(e)
        return h


class ESIM(nn.Module):
    def __init__(self, V, dim=200, hid=160, emb_init=None, drop=0.3, nfeat=0):
        super().__init__()
        self.enc = Encoder(V, dim, hid, emb_init, drop)
        d = self.enc.out
        self.proj = nn.Sequential(nn.Linear(d * 4, d), nn.ReLU(), nn.Dropout(drop))
        self.comp = nn.LSTM(d, hid, batch_first=True, bidirectional=True)
        self.nfeat = nfeat
        self.head = nn.Sequential(
            nn.Linear(d * 4 + nfeat, 300), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(300, 100), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(100, 1))

    @staticmethod
    def _pool(h, m):
        mm = m.unsqueeze(-1).float()
        avg = (h * mm).sum(1) / mm.sum(1).clamp(min=1e-6)
        mx = h.masked_fill(~m.unsqueeze(-1), -1e4).max(1).values
        return torch.cat([avg, mx], -1)

    def forward(self, t, c, feat=None):
        tm, cm = t != 0, c != 0
        ht, hc = self.enc(t), self.enc(c)
        att = torch.bmm(ht, hc.transpose(1, 2))                       # [B,T,C]
        att = att.masked_fill(~cm.unsqueeze(1), -1e4)
        at = torch.bmm(F.softmax(att, -1), hc)                        # title aligned to content
        attc = att.masked_fill(~tm.unsqueeze(2), -1e4)
        ac = torch.bmm(F.softmax(attc, 1).transpose(1, 2), ht)        # content aligned to title
        vt = self.proj(torch.cat([ht, at, ht - at, ht * at], -1))
        vc = self.proj(torch.cat([hc, ac, hc - ac, hc * ac], -1))
        vt, _ = self.comp(vt); vc, _ = self.comp(vc)
        z = torch.cat([self._pool(vt, tm), self._pool(vc, cm)], -1)
        if self.nfeat and feat is not None:
            z = torch.cat([z, feat], -1)
        return self.head(z).squeeze(-1)
