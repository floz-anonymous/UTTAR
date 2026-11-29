"""Pre-compute frozen Ultrasound-CLIP patch tokens V = f_v(I) for every KMVE image (fp16, N=196, d_v=768)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import image_index, load_cases

MODEL_NAME = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def load_trunk(ckpt):
    """Frozen Ultrasound-CLIP ViT-B/16 trunk f_v and its preprocessing (224 x 224, CLIP normalisation)."""
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict({k[len("base_clip."):]: v for k, v in sd.items() if k.startswith("base_clip.")}, strict=True)
    return model.visual.trunk.cuda().eval(), preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmve", required=True)
    ap.add_argument("--ckpt", required=True, help="released Ultrasound-CLIP checkpoints.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=128)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    trunk, preprocess = load_trunk(args.ckpt)

    cases = load_cases(args.kmve)
    index = image_index(cases)
    paths = sorted(index, key=index.get)
    feats = np.lib.format.open_memmap(out / "patch_tokens.npy", mode="w+", dtype=np.float16, shape=(len(paths), 196, 768))
    with torch.no_grad():
        for i in range(0, len(paths), args.bs):
            x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + args.bs]]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tok = trunk.forward_features(x)[:, 1:]  # drop CLS: the paper uses the N patch tokens
            feats[i:i + len(x)] = tok.float().cpu().numpy().astype(np.float16)
            if i % (args.bs * 20) == 0:
                print(f"{i}/{len(paths)}", flush=True)
    feats.flush()
    (out / "patch_index.json").write_text(json.dumps(index))
    (out / "info.json").write_text(json.dumps({"encoder": "Ultrasound-CLIP released checkpoint (BiomedCLIP ViT-B/16)",
                                               "n_images": len(paths), "tokens": 196, "dim": 768,
                                               "preprocess": str(preprocess)}, indent=2))
    print("done", len(paths))


if __name__ == "__main__":
    main()
