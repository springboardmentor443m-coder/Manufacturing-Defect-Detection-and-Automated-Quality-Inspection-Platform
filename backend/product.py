# Product classifier: small CNN trained from scratch (no pretrained weights)
import torch, torch.nn as nn, torch.nn.functional as F

SIZE = 128

class Block(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.a = nn.Sequential(nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU(),
                            nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        s.skip = nn.Sequential(nn.Conv2d(i, o, 1, 2, bias=False), nn.BatchNorm2d(o))
    def forward(s, x):
        return F.silu(s.a(x) + s.skip(x))

class ProductNet(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.body = nn.Sequential(Block(3, 32), Block(32, 64), Block(64, 128), Block(128, 256), Block(256, 256))
        s.head = nn.Linear(256, n)
    def forward(s, x):                       # x: N,3,SIZE,SIZE in 0..1
        f = s.body((x - .5) / .25).mean((2, 3))
        return s.head(f), F.normalize(f, dim=1)
