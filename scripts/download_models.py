"""Download official foundation-model weights into ./checkpoints (needs internet access to
github.com, dl.fbaipublicfiles.com, openaipublic.azureedge.net and huggingface.co).

    python scripts/download_models.py --all
"""
import argparse
import os
import urllib.request

CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")
URLS = {
    "groundingdino": ("https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/"
                      "groundingdino_swint_ogc.pth", "groundingdino_swint_ogc.pth"),
    "sam2": ("https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
             "sam2.1_hiera_small.pt"),
}


def fetch(url, name):
    os.makedirs(CKPT, exist_ok=True)
    dst = os.path.join(CKPT, name)
    if os.path.exists(dst):
        print("exists", dst); return
    print("downloading", url)
    urllib.request.urlretrieve(url, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--models", nargs="*", default=[])
    a = ap.parse_args()
    sel = ["dinov2", "clip", "groundingdino", "sam2"] if a.all else a.models
    if "dinov2" in sel:
        import torch
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")  # cached under ~/.cache/torch/hub
    if "clip" in sel:
        import clip
        clip.load("ViT-B/16", device="cpu")  # cached under ~/.cache/clip
    for k in ("groundingdino", "sam2"):
        if k in sel:
            fetch(*URLS[k])
    if "groundingdino" in sel:
        # Grounding DINO's text branch also needs bert-base-uncased from the Hugging Face hub
        from transformers import AutoModel, AutoTokenizer
        AutoTokenizer.from_pretrained("bert-base-uncased"); AutoModel.from_pretrained("bert-base-uncased")


if __name__ == "__main__":
    main()
