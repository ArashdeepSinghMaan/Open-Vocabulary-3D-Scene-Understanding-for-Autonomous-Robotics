"""Experiment 5: deployment & optimisation of the fusion stage (CPU measurements).

Measures per-frame latency of every fusion head at two feature configurations:
  * proxy   - the dims used in this repo's experiments (48-d @24x32, 64-d @12x16)
  * real    - DINOv2 ViT-S/14 (384-d @24x32) + CLIP ViT-B/16 dense (512-d @21x28), 512-d text
for PyTorch FP32, PyTorch BF16 (autocast), ONNX Runtime FP32 and ONNX Runtime
dynamic INT8. Also checks ONNX numerical agreement and reports file sizes.
Backbone (DINOv2/CLIP/Grounding DINO/SAM 2) latency is NOT measured here - it
needs the real weights and a GPU (see deployment/tensorrt and deployment/jetson).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RESULTS, log, save_json  # noqa: E402

from models.fusion import CrossAttentionFusion, DinoOnly, LinearFusion, SimilarityFusion  # noqa: E402

OUT = os.path.join(RESULTS, "deployment")
ONNX_DIR = os.path.join(OUT, "onnx")
torch.set_num_threads(2)

CONFIGS = {
    "proxy": dict(dd=48, dc=64, dt=64, hw_d=(24, 32), hw_c=(12, 16)),
    "real (DINOv2-S + CLIP-B/16)": dict(dd=384, dc=512, dt=512, hw_d=(24, 32), hw_c=(21, 28)),
}
K = 9


class Wrapped(torch.nn.Module):
    """Fixed grid sizes baked in so the graph exports cleanly."""

    def __init__(self, m, hw_d, hw_c):
        super().__init__()
        self.m, self.hw_d, self.hw_c = m, hw_d, hw_c

    def forward(self, f_d, f_c, text):
        return self.m(f_d, f_c, self.hw_d, self.hw_c, text)


def bench(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e3), float(np.percentile(t, 90) * 1e3)


def main():
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    os.makedirs(ONNX_DIR, exist_ok=True)
    rows = []
    for cname, c in CONFIGS.items():
        builders = {
            "DINOv2 only": lambda: DinoOnly(c["dd"], c["dc"], c["dt"]),
            "Linear fusion": lambda: LinearFusion(c["dd"], c["dc"], c["dt"]),
            "Similarity fusion": lambda: SimilarityFusion(c["dd"], c["dc"], c["dt"]),
            "Cross-attention": lambda: CrossAttentionFusion(c["dd"], c["dc"], c["dt"], 128, 4, 1),
            "Cross-attention + encoder": lambda: CrossAttentionFusion(c["dd"], c["dc"], c["dt"], 128, 4, 1, 1),
        }
        nd, nc = c["hw_d"][0] * c["hw_d"][1], c["hw_c"][0] * c["hw_c"][1]
        torch.manual_seed(0)
        f_d, f_c = torch.randn(1, nd, c["dd"]), torch.nn.functional.normalize(torch.randn(1, nc, c["dc"]), dim=-1)
        text = torch.nn.functional.normalize(torch.randn(K, c["dt"]), dim=-1)
        for name, b in builders.items():
            m = Wrapped(b().eval(), c["hw_d"], c["hw_c"]).eval()
            params = sum(p.numel() for p in m.parameters())
            row = {"config": cname, "method": name, "params": params}
            with torch.inference_mode():
                ref = m(f_d, f_c, text)
                row["torch_fp32_ms"], row["torch_fp32_p90_ms"] = bench(lambda: m(f_d, f_c, text))
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out_bf16 = m(f_d, f_c, text).float()
                    row["torch_bf16_ms"], _ = bench(lambda: m(f_d, f_c, text))
                row["bf16_argmax_agreement"] = float((out_bf16.argmax(-1) == ref.argmax(-1)).float().mean())
            path = os.path.join(ONNX_DIR, f"{cname.split()[0]}_{name.replace(' ', '_').replace('+', 'plus')}.onnx")
            try:
                torch.onnx.export(m, (f_d, f_c, text), path, input_names=["f_dino", "f_clip", "text_emb"],
                                  output_names=["logits"], opset_version=17, dynamo=False)
                so = ort.SessionOptions(); so.intra_op_num_threads = 2
                sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
                feed = {"f_dino": f_d.numpy(), "f_clip": f_c.numpy(), "text_emb": text.numpy()}
                feed = {i.name: feed[i.name] for i in sess.get_inputs()}  # unused inputs are pruned on export
                o = sess.run(None, feed)[0]
                row["onnx_max_abs_diff"] = float(np.abs(o - ref.numpy()).max())
                row["ort_fp32_ms"], _ = bench(lambda: sess.run(None, feed))
                row["onnx_fp32_MB"] = os.path.getsize(path) / 1e6
                qpath = path.replace(".onnx", "_int8.onnx")
                quantize_dynamic(path, qpath, weight_type=QuantType.QInt8)
                qs = ort.InferenceSession(qpath, so, providers=["CPUExecutionProvider"])
                oq = qs.run(None, feed)[0]
                row["ort_int8_ms"], _ = bench(lambda: qs.run(None, feed))
                row["onnx_int8_MB"] = os.path.getsize(qpath) / 1e6
                row["int8_argmax_agreement"] = float((oq.argmax(-1) == ref.numpy().argmax(-1)).mean())
            except Exception as e:  # keep benchmarking the other modules
                row["onnx_error"] = repr(e)[:300]
            rows.append(row)
            log(cname, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                              if k not in ("config", "method")})
    save_json(rows, os.path.join(OUT, "exp5_fusion_latency_cpu.json"))
    # keep only the real-dim cross-attention ONNX for the TensorRT recipe; remove the rest to keep the repo light
    for f in os.listdir(ONNX_DIR):
        if f != "real_Cross-attention.onnx":
            os.remove(os.path.join(ONNX_DIR, f))
    log("done")


if __name__ == "__main__":
    main()
