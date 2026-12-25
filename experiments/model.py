"""MA-TCL with the frozen part of VideoMAE split off, so that its output is computed once and cached."""
import torch, torch.nn as nn, torch.nn.functional as F
from common import *

def load_backbone():
    from transformers import VideoMAEModel, VideoMAEConfig
    if SMOKE:                                       # no download in the code test
        torch.manual_seed(0); return VideoMAEModel(VideoMAEConfig())
    return VideoMAEModel.from_pretrained(MODEL_CKPT)

def layer_out(o):
    return o[0] if isinstance(o, tuple) else o

class FrozenPart(nn.Module):
    """Patch embedding + blocks 1-9. These never receive gradients in the paper's recipe."""
    def __init__(self, b):
        super().__init__(); self.emb, self.layers = b.embeddings, nn.ModuleList(b.encoder.layer[:FROZEN])
    def forward(self, px):
        h = self.emb(px, None)
        for l in self.layers:
            h = layer_out(l(h))
        return h

class MATCL(nn.Module):
    """fusion='pooled': the submitted model (one video token, one TCL token; attention weight is always 1).
    fusion='segment': 8 temporal tokens per stream, so the TCL key really re-weights time."""
    def __init__(self, backbone, fusion):
        super().__init__(); self.fusion = fusion
        self.blocks = nn.ModuleList(backbone.encoder.layer[FROZEN:]); self.norm = backbone.layernorm
        self.tcl_encoder = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Dropout(.5), nn.Linear(64, 128), nn.ReLU(), nn.Dropout(.5), nn.Linear(128, 256))
        self.w_p = nn.Linear(256, DIM)              # registered, hence trained (it was re-created at every call before)
        self.attention = nn.MultiheadAttention(DIM, 8, dropout=.2, batch_first=True)
        self.risk_gate = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 1), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(DIM + 256, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(.6), nn.Linear(512, 256), nn.Dropout(.5))
        self.classifier = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(.4), nn.Linear(128, 2))
        self.seg_encoder = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 256))   # last, so shared parts start identical in all arms

    def video(self, tok):
        h = tok
        for l in self.blocks:
            h = layer_out(l(h))
        if self.norm is not None:
            h = self.norm(h)
        return h.reshape(h.size(0), NSEG, -1, DIM).mean(2)          # (B, 8 segments, 768)

    def head(self, seg, d16, d6, need_attn=False):
        enc = self.tcl_encoder(d16); g = self.risk_gate(enc)
        if self.fusion == "pooled":
            q = seg.mean(1, keepdim=True); k = self.w_p(enc).unsqueeze(1)
        else:
            q = seg; k = self.w_p(self.seg_encoder(d6))
        a, w = self.attention(q, k, q, need_weights=need_attn)
        x = a.mean(1) * (1 + g)
        o = self.classifier(self.fuse(torch.cat([x, enc], 1)))
        return (o, w, g) if need_attn else o

    def forward(self, tok, d16, d6):
        return self.head(self.video(tok), d16, d6)
