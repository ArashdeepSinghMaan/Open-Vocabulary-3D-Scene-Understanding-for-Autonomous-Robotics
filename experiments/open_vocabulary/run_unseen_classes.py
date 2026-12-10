"""Open-vocabulary follow-up: does supervised fusion training destroy zero-shot recognition,
and does a *seen-vocabulary softmax* prevent it?

Finding from run_fusion.py: when 'mud' is absent from the fusion-training labels,
every trained head (linear / similarity / cross-attention) loses the class
almost completely, while the training-free heads keep CLIP's zero-shot ability.
Cause: with a softmax over all prompts, the loss actively pushes probability
away from any prompt never seen as a target.

Fix tested here: compute the training softmax only over the prompts present in
the training vocabulary (unseen prompt logits masked to -inf). At test time all
prompts are used. Repeated for three held-out classes: mud, water, rubble.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATA, RESULTS, build_split, log, save_json, seed_all  # noqa: E402

from feature_alignment.run_fusion import evaluate, featurize, method_factories, patch_targets  # noqa: E402
from simulation.proxy_backbones import BagOfWordsTextEncoder, CoarseLanguageProxy, DenseAppearanceProxy  # noqa: E402
from simulation.terrain_sim import K, NAMES, PROMPTS  # noqa: E402

torch.set_num_threads(2)


def train(model, f_d, f_c, tgt, hw_d, hw_c, text, class_mask=None, steps=400, batch=8, lr=2e-3, seed=0):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, len(f_d), (batch,), generator=g)
        logits = model(f_d[idx], f_c[idx], hw_d, hw_c, text)
        if class_mask is not None:
            logits = logits.masked_fill(~class_mask, float("-inf"))
        t = tgt[idx]
        valid = t.sum(-1) > 0
        lp = logits[valid].log_softmax(-1)
        loss = -(t[valid] * torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()


def main():
    seed_all(0)
    tr, te = build_split("train"), build_split("test")
    text = BagOfWordsTextEncoder(64).encode(PROMPTS)
    clip = CoarseLanguageProxy(64); clip.load_state_dict(torch.load(os.path.join(os.path.dirname(DATA), "checkpoints", "clip_proxy.pt")))
    dino = DenseAppearanceProxy(); dino.fit(tr["rgb"][::4])
    fd_tr, fc_tr, hw_d, hw_c = featurize(tr["rgb"], dino, clip)
    fd_te, fc_te, _, _ = featurize(te["rgb"], dino, clip)
    tgt_all = torch.tensor(patch_targets(tr["labels"], K))
    facts = method_factories(fd_tr.shape[-1], fc_tr.shape[-1], 64)
    gt = te["labels"].astype(np.int64)
    rows = []
    for held in ("mud", "water", "rubble"):
        h = NAMES.index(held)
        tgt = tgt_all.clone(); tgt[..., h] = 0
        s = tgt.sum(-1, keepdim=True)
        tgt = torch.where(s > 0.5, tgt / s.clamp(min=1e-6), torch.zeros_like(tgt))
        mask = torch.ones(K, dtype=torch.bool); mask[h] = False
        for name in ("CLIP only (zero-shot)", "Linear fusion", "Similarity fusion (learned)", "Cross-attention"):
            for loss_name, cm in (("all-prompt softmax", None), ("seen-vocabulary softmax", mask)):
                if "zero-shot" in name and cm is not None:
                    continue
                torch.manual_seed(0)
                m = facts[name]()
                train(m, fd_tr, fc_tr, tgt, hw_d, hw_c, text, class_mask=cm)
                met, pred = evaluate(m, fd_te, fc_te, hw_d, hw_c, text, te["labels"], return_preds=True)
                hp = gt == h
                row = {"held_out": held, "method": name, "training_loss": "-" if "zero-shot" in name else loss_name,
                       "unseen_iou": met["per_class_iou"][h], "unseen_recall": float((pred[hp] == h).mean()),
                       "mIoU_seen": float(np.mean([v for j, v in enumerate(met["per_class_iou"]) if j != h])),
                       "mIoU_all": met["mIoU"]}
                rows.append(row)
                log(row)
    save_json(rows, os.path.join(RESULTS, "fusion", "exp_open_vocab_seen_softmax.json"))


if __name__ == "__main__":
    main()
