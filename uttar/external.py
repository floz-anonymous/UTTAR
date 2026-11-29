"""External labelled evaluation on DDTI (thyroid) and BUS-BRA (breast) (rebuttal R1-W1, R1-W4).

Neither set has free-text reports, so they test the verified answers and the evidence regions, not report text.
  DDTI     XML per case (composition, echogenicity, margins, calcifications, <mark><image>, <svg> polygons);
           images <case>_<image>.jpg. Labels map to six thyroid attribute slots (SLOT_MAP below).
  BUS-BRA  bus_data.csv + Images/bus_<id>.png + Masks/mask_<id>.png; every image shows a lesion, so only
           presence recall (B_nodule) is defined.
Modes: zero-shot (KMVE-trained model unchanged) and --finetune (Stage 3 verifier fine-tuned on a 70/10/20 split).
Evidence: pointing accuracy (attention maximum inside the lesion) and IoU of the top-20% attention region, for the
question-conditioned evidence A_k mapped to patches through the Q-Former cross-attention (as in infer.py).
"""
import argparse
import csv
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_features import load_trunk
from data import DecTokenizer, load_cases
from model import Stage1
from train import KMVE, QIDX, UTTAR, build_text_cache, frozen_question_tokens

SLOT_MAP = {  # DDTI field value -> {qid: answer}
    "composition": {"cystic": {"T_nodule_anechoic": 1}, "spongiform": {"T_nodule_mixed": 1},
                    "mixed": {"T_nodule_mixed": 1}, "predominantly solid": {"T_nodule_mixed": 1},
                    "solid": {"T_nodule_anechoic": 0, "T_nodule_mixed": 0}},
    "echogenicity": {"hypoechogenicity": {"T_nodule_hypo": 1}, "marked hypoechogenicity": {"T_nodule_hypo": 1},
                     "isoechogenicity": {"T_nodule_iso_hyper": 1, "T_nodule_hypo": 0},
                     "hyperechogenicity": {"T_nodule_iso_hyper": 1, "T_nodule_hypo": 0}},
    "margins": {"well defined": {"T_nodule_boundary_clear": 1}, "ill defined": {"T_nodule_boundary_clear": 0},
                "microlobulated": {"T_nodule_boundary_clear": 0}, "spiculated": {"T_nodule_boundary_clear": 0},
                "macrolobulated": {"T_nodule_boundary_clear": 0}},
    "calcifications": {"non": {"T_nodule_calc": 0}, "microcalcifications": {"T_nodule_calc": 1},
                       "macrocalcifications": {"T_nodule_calc": 1}, "peripheral": {"T_nodule_calc": 1}},
}


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def load_ddti(root):
    root, items = Path(root), []
    for x in sorted(root.glob("*.xml")):
        r = ET.parse(x).getroot()
        labels = {}
        for field, table in SLOT_MAP.items():
            labels.update(table.get(norm(r.findtext(field)), {}))
        for mark in r.findall("mark"):
            img = root / f"{r.findtext('number')}_{mark.findtext('image')}.jpg"
            polys = []
            try:
                for reg in json.loads(mark.findtext("svg") or "[]"):
                    polys.append([(pt["x"], pt["y"]) for pt in reg["points"]])
            except json.JSONDecodeError:
                pass
            if img.exists():
                items.append({"id": img.stem, "path": str(img), "patient": r.findtext("number"),
                              "labels": labels | {"T_nodule": 1}, "polys": polys})
    return items


def load_busbra(root):
    root, items = Path(root), []
    for row in csv.DictReader(open(root / "bus_data.csv", encoding="utf-8")):
        i = row["ID"]
        items.append({"id": i, "path": str(root / "Images" / f"{i}.png"), "patient": i.split("-")[0],
                      "mask": str(root / "Masks" / f"{i.replace('bus', 'mask')}.png"), "labels": {"B_nodule": 1}})
    return items


def lesion_mask(it, size):
    if "mask" in it:
        return np.asarray(Image.open(it["mask"]).convert("L").resize(size, Image.NEAREST)) > 127
    w, h = Image.open(it["path"]).size
    m = Image.new("L", (w, h), 0)
    for poly in it.get("polys", []):
        if len(poly) > 2:
            ImageDraw.Draw(m).polygon(poly, fill=255)
    return np.asarray(m.resize(size, Image.NEAREST)) > 127


@torch.no_grad()
def predict(model, trunk, preprocess, items, qt, et, D, ver=None):
    ver = ver or model.ver
    out = []
    for it in items:
        x = preprocess(Image.open(it["path"]).convert("RGB"))[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            V = trunk.forward_features(x)[:, 1:].float()  # one frame: 196 patch tokens, image slot 0
            zv, qf = model.s1.visual(V, torch.zeros(1, 196, dtype=torch.long, device="cuda"),
                                     torch.zeros(1, 196, dtype=torch.bool, device="cuda"), return_attn=True)
            qj = torch.tensor([QIDX[q] for q in it["labels"]], device="cuda")
            logit, A, _ = ver(zv.expand(len(qj), -1, -1), qt[qj], D.QM[qj], et[qj], D.EM[qj], return_attn=True)
        p = torch.sigmoid(logit.float()).tolist()
        pres = [k for k, q in enumerate(it["labels"]) if q in ("T_nodule", "B_nodule")][0]
        w = (A[pres].float() * D.QM[qj[pres]].float()[:, None]).sum(0)  # mass per query
        heat = (w[:, None] * qf[0].float()).sum(0).view(14, 14)  # [14, 14] patch heat map
        out.append({"id": it["id"], "p": dict(zip(it["labels"], p)), "heat": heat.cpu().numpy()})
    return out


def evidence_scores(items, preds, top=0.2):
    point, ious = [], []
    for it, pr in zip(items, preds):
        m = lesion_mask(it, (224, 224))
        if not m.any():
            continue
        h = F.interpolate(torch.tensor(pr["heat"])[None, None], size=(224, 224), mode="bilinear")[0, 0].numpy()
        y, x = np.unravel_index(h.argmax(), h.shape)
        point.append(bool(m[y, x]))
        r = h >= np.quantile(h, 1 - top)
        ious.append((r & m).sum() / max((r | m).sum(), 1))
    return {"pointing": round(float(np.mean(point)), 3), "IoU": round(float(np.mean(ious)), 3), "n": len(point)}


def answer_scores(items, preds, dataset):
    if dataset == "busbra":
        return {"presence_recall": round(float(np.mean([p["p"]["B_nodule"] >= 0.5 for p in preds])), 3)}
    f1s = []
    for q in sorted({q for it in items for q in it["labels"]} - {"T_nodule"}):
        g = [it["labels"][q] for it in items if q in it["labels"]]
        y = [int(p["p"][q] >= 0.5) for it, p in zip(items, preds) if q in it["labels"]]
        if len(set(g)) > 1:
            f1s.append(f1_score(g, y, average="macro"))
    return {"macro_F1": round(float(np.mean(f1s)), 3), "slots": len(f1s)}


def split_patients(items, seed):
    pats = sorted({it["patient"] for it in items}); random.Random(seed).shuffle(pats)
    n = len(pats); cut = {p: ("train" if i < 0.7 * n else "val" if i < 0.8 * n else "test") for i, p in enumerate(pats)}
    return {s: [it for it in items if cut[it["patient"]] == s] for s in ("train", "val", "test")}


def finetune(model, trunk, preprocess, sp, qt, et, D, dataset, epochs=10, lr=1e-5):
    ver = model.ver
    ver.train()
    opt = torch.optim.AdamW(ver.parameters(), lr=lr, weight_decay=0.05)
    for _ in range(epochs):
        random.shuffle(sp["train"])
        for it in sp["train"]:
            x = preprocess(Image.open(it["path"]).convert("RGB"))[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                V = trunk.forward_features(x)[:, 1:].float()
                zv, _ = model.s1.visual(V, torch.zeros(1, 196, dtype=torch.long, device="cuda"),
                                        torch.zeros(1, 196, dtype=torch.bool, device="cuda"))
            qj = torch.tensor([QIDX[q] for q in it["labels"]], device="cuda")
            y = torch.tensor(list(it["labels"].values()), dtype=torch.float, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = ver(zv.expand(len(qj), -1, -1), qt[qj], D.QM[qj], et[qj], D.EM[qj])
            loss = F.binary_cross_entropy_with_logits(lg.float(), y)
            opt.zero_grad(); loss.backward(); opt.step()
    ver.eval()
    return ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmve", required=True)
    ap.add_argument("--patch-cache", required=True)
    ap.add_argument("--ckpt", required=True, help="released Ultrasound-CLIP checkpoints.pt")
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", choices=["ddti", "busbra"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    run = Path(args.run)
    cases = load_cases(args.kmve)
    dec = DecTokenizer([c["report"] for c in cases if c["split"] == "train"])
    D = KMVE(cases, build_text_cache(cases, run), dec, args.patch_cache)
    model = UTTAR(Stage1(), dec.vocab_size).cuda()
    model.load_state_dict(torch.load(run / "phaseB_best.pt", weights_only=True)["model"]); model.eval()
    qt, et = frozen_question_tokens(model, D)
    trunk, preprocess = load_trunk(args.ckpt)
    items = load_ddti(args.root) if args.dataset == "ddti" else load_busbra(args.root)
    sp = split_patients(items, args.seed)
    test = sp["test"] if args.finetune else items
    ver = finetune(model, trunk, preprocess, sp, qt, et, D, args.dataset) if args.finetune else None
    preds = predict(model, trunk, preprocess, test, qt, et, D, ver)
    res = {"dataset": args.dataset, "setting": "fine-tuned" if args.finetune else "zero-shot", "images": len(test),
           "patients": len({it["patient"] for it in test}), "answers": answer_scores(test, preds, args.dataset),
           "evidence": evidence_scores(test, preds), "seed": args.seed}
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
