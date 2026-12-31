"""Paylaşılan zamansal kodlayıcı + iki başlık (faz, arıza)."""
import torch, torch.nn as nn
from config import CHANNELS, FAILURES, PHASES


class CNN(nn.Module):
    def __init__(self, c_in, h=64):
        super().__init__()
        def blk(a, b, d): return nn.Sequential(nn.Conv1d(a, b, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(b), nn.ReLU())
        self.net = nn.Sequential(blk(c_in, h, 1), blk(h, h, 2), blk(h, 2 * h, 4)); self.out = 4 * h

    def forward(self, x):
        z = self.net(x.transpose(1, 2)); return torch.cat([z.mean(-1), z[..., -1]], 1)


class GRU(nn.Module):
    def __init__(self, c_in, h=96):
        super().__init__(); self.net = nn.GRU(c_in, h, batch_first=True); self.out = h

    def forward(self, x): return self.net(x)[0][:, -1]


class LSTM(nn.Module):
    def __init__(self, c_in, h=96):
        super().__init__(); self.net = nn.LSTM(c_in, h, batch_first=True); self.out = h

    def forward(self, x): return self.net(x)[0][:, -1]


class TwoHead(nn.Module):
    def __init__(self, enc="cnn", relative=True):
        super().__init__()
        self.enc = dict(cnn=CNN, gru=GRU, lstm=LSTM)[enc](len(CHANNELS) * (2 if relative else 1))
        self.drop = nn.Dropout(.2)
        self.phase, self.fail = nn.Linear(self.enc.out, len(PHASES)), nn.Linear(self.enc.out, len(FAILURES))

    def forward(self, x):
        z = self.drop(self.enc(x)); return self.phase(z), self.fail(z)
