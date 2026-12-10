from .projection import (ClipOnly, DinoOnly, FusionBase, LinearFusion, TextSpaceHead,
                         resample_tokens, sincos_pos_embed_2d)
from .similarity_fusion import SimilarityFusion
from .cross_attention import CrossAttentionFusion

FUSION_REGISTRY = {
    "dinov2_only": DinoOnly,
    "clip_only": ClipOnly,
    "linear_fusion": LinearFusion,
    "similarity_fusion": SimilarityFusion,
    "cross_attention": CrossAttentionFusion,
}


def build_fusion(name: str, d_dino: int, d_clip: int, d_text: int, **kw) -> FusionBase:
    return FUSION_REGISTRY[name](d_dino, d_clip, d_text, **kw)
