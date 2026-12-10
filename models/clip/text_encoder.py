"""CLIP text encoder with prompt-template ensembling for terrain descriptions."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

TERRAIN_TEMPLATES = (
    "a photo of {}.",
    "a robot camera view of {}.",
    "a close-up photo of {} on the ground.",
    "an outdoor scene with {}.",
    "{} seen from a ground vehicle.",
)


class CLIPTextEncoder:
    def __init__(self, model, tokenizer, device: str = "cpu", templates: Sequence[str] = TERRAIN_TEMPLATES):
        """``model``/``tokenizer``: an ``openai/CLIP`` model and ``clip.tokenize`` (or open_clip equivalents)."""
        self.model, self.tokenizer, self.device, self.templates = model, tokenizer, device, tuple(templates)

    @classmethod
    def from_pretrained(cls, name: str = "ViT-B/16", device: str = "cpu", **kw):
        import clip  # pip install git+https://github.com/openai/CLIP.git
        model, _ = clip.load(name, device=device)
        return cls(model, clip.tokenize, device, **kw)

    @torch.inference_mode()
    def encode(self, prompts: Sequence[str], ensemble: bool = True) -> torch.Tensor:
        """Returns L2-normalised (K, D) text embeddings, one per prompt."""
        out = []
        for p in prompts:
            texts = [t.format(p) for t in self.templates] if ensemble else [p]
            tok = self.tokenizer(texts).to(self.device)
            e = F.normalize(self.model.encode_text(tok).float(), dim=-1).mean(0)
            out.append(F.normalize(e, dim=-1))
        return torch.stack(out)
