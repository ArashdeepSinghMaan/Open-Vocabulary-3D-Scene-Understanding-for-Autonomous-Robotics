"""Export a trained fusion head to ONNX (fixed grid sizes).

python deployment/onnx/export_fusion.py --ckpt data/checkpoints/fusion_cross_attention_real.pt \
    --dd 384 --dc 512 --dt 512 --hw-d 24 32 --hw-c 21 28 --out fusion.onnx
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models.fusion import CrossAttentionFusion  # noqa: E402


class Wrapped(torch.nn.Module):
    def __init__(self, m, hw_d, hw_c):
        super().__init__(); self.m, self.hw_d, self.hw_c = m, hw_d, hw_c

    def forward(self, f_d, f_c, text):
        return self.m(f_d, f_c, self.hw_d, self.hw_c, text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--out", default="fusion.onnx")
    ap.add_argument("--dd", type=int, default=384); ap.add_argument("--dc", type=int, default=512)
    ap.add_argument("--dt", type=int, default=512); ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--hw-d", type=int, nargs=2, default=[24, 32]); ap.add_argument("--hw-c", type=int, nargs=2, default=[21, 28])
    a = ap.parse_args()
    m = CrossAttentionFusion(a.dd, a.dc, a.dt, 128, 4, 1)
    if a.ckpt:
        m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    w = Wrapped(m.eval(), tuple(a.hw_d), tuple(a.hw_c))
    nd, nc = a.hw_d[0] * a.hw_d[1], a.hw_c[0] * a.hw_c[1]
    x = (torch.randn(1, nd, a.dd), torch.randn(1, nc, a.dc), torch.randn(a.k, a.dt))
    torch.onnx.export(w, x, a.out, input_names=["f_dino", "f_clip", "text_emb"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    print("wrote", a.out)
