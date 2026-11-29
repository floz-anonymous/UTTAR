"""Direct multi-label classifier (MLC) baselines over the shared Stage-1 tokens Z_v (rebuttal R1-W5, R3-W3).

No draft, planner or knowledge graph: every schema slot of the study's organ is predicted from Z_v of the
selected UTTAR checkpoint (Q-Former and g_v frozen), trained with BCE on the same extractor labels a*_k with the
Phase-B schedule. Heads:
  pooled      attention pooling over Z_v + 2-layer MLP -> one logit per slot
  slotquery   one learned query per slot; [slot queries; Z_v] through a 4-layer pre-norm Transformer encoder
              (d = 256, 8 heads, the configuration of f_ver) -> linear head on each slot query
  --cons      adds λ3·L_cons (λ3 = 0.3) during training and the parent-child filter at inference
  --share-slots  ties heads across organs by attribute (B_nodule_hypo ~ T_nodule_hypo); needed for the
                 leave-one-organ-out setting (--train-organs Breast Liver, tested on Thyroid)
Output: predictions_<split>.jsonl with "gold_p" / "gold_qa" (the reference-instantiated questions, as in infer.py),
plus "p_all" for every organ slot, so analysis.py applies unchanged. With --uttar-pred the UTTAR planner's question
list is attached to every record ("planned"); analysis.py --planned-only then scores every system on the same items.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DecTokenizer, load_cases
from metrics import qa
from model import Stage1, cons_loss
from schema import ORGAN_QIDS, PARENT_CHILD, QUESTIONS, apply_parent_filter
from train import KMVE, QIDX, UTTAR, build_text_cache, cosine_lr


def slot_key(qid, share):
    return qid.split("_", 1)[1] if share else qid


class Pooled(nn.Module):
    def __init__(self, n_out, d=256):
        super().__init__()
        self.att = nn.Linear(d, 1)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * d, n_out))

    def forward(self, zv):
        a = torch.softmax(self.att(zv).squeeze(-1), -1)
        return self.mlp((a.unsqueeze(-1) * zv).sum(1))


class SlotQuery(nn.Module):
    def __init__(self, n_out, d=256, layers=4, heads=8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_out, d) * 0.02)
        self.type = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln, self.w = nn.LayerNorm(d), nn.Linear(d, 1)
        self.n = n_out

    def forward(self, zv):
        x = torch.cat([self.q.expand(zv.size(0), -1, -1) + self.type.weight[0], zv + self.type.weight[1]], 1)
        return self.w(self.ln(self.enc(x)[:, :self.n])).squeeze(-1)


@torch.no_grad()
def all_zv(model, D, bs=256):
    out = []
    for i in range(0, len(D.split), bs):
        b = torch.arange(i, min(i + bs, len(D.split)), device="cuda")
        V, slot, vpad = D.V(b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.s1.visual(V, slot, vpad)[0].float())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmve", required=True)
    ap.add_argument("--patch-cache", required=True)
    ap.add_argument("--run", required=True, help="UTTAR training folder (phaseB_best.pt, text_cache.pt)")
    ap.add_argument("--head", choices=["pooled", "slotquery"], default="slotquery")
    ap.add_argument("--cons", action="store_true")
    ap.add_argument("--share-slots", action="store_true")
    ap.add_argument("--train-organs", nargs="+", default=["Breast", "Thyroid", "Liver"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam3", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uttar-pred", default="", help="UTTAR predictions_<split>.jsonl ({split} is substituted)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    run, out = Path(args.run), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.kmve)
    dec = DecTokenizer([c["report"] for c in cases if c["split"] == "train"])
    D = KMVE(cases, build_text_cache(cases, run), dec, args.patch_cache)
    model = UTTAR(Stage1(), dec.vocab_size).cuda()
    model.load_state_dict(torch.load(run / "phaseB_best.pt", weights_only=True)["model"]); model.eval()
    Z = all_zv(model, D)

    keys = sorted({slot_key(q.qid, args.share_slots) for q in QUESTIONS})
    kidx = {k: i for i, k in enumerate(keys)}
    q2k = torch.tensor([kidx[slot_key(q.qid, args.share_slots)] for q in QUESTIONS], device="cuda")
    head = (Pooled(len(keys)) if args.head == "pooled" else SlotQuery(len(keys))).cuda()
    pcs = torch.tensor([(QIDX[p], QIDX[c]) for p, c in PARENT_CHILD], device="cuda")
    organ_mask = torch.zeros(len(cases), len(QUESTIONS), dtype=torch.bool, device="cuda")
    for i, c in enumerate(cases):
        organ_mask[i, [QIDX[q] for q in ORGAN_QIDS[c["organ"]]]] = True

    def logits(b):
        return head(Z[b])[:, q2k]  # [B, 52]

    def evaluate(split):
        idx = D.idx(split)
        with torch.no_grad():
            P = torch.sigmoid(torch.cat([logits(idx[i:i + 512]) for i in range(0, len(idx), 512)])).cpu().numpy()
        recs, items = [], []
        for j, gi in enumerate(idx.tolist()):
            c = cases[gi]
            pa = {q: float(P[j, QIDX[q]]) for q in ORGAN_QIDS[c["organ"]]}
            ans = {q: int(v >= 0.5) for q, v in pa.items()}
            if args.cons:
                ans = apply_parent_filter(ans)
            items += [(q, a, ans[q]) for q, a in c["qa"].items()]
            recs.append({"organ": c["organ"], "uid": c["uid"], "split": split, "report": c["report"], "p_all": pa,
                         "gold_qa": c["qa"], "gold_p": {q: round(pa[q], 4) for q in c["qa"]}, "answers_all": ans})
        return recs, qa(items)

    tr = torch.tensor([i for i in D.idx("train").tolist() if cases[i]["organ"] in args.train_organs], device="cuda")
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.05)
    steps = len(tr) // args.bs; total = steps * args.epochs; step, best = 0, -1
    for ep in range(args.epochs):
        perm = tr[torch.randperm(len(tr), device="cuda")]
        head.train()
        for k in range(steps):
            b = perm[k * args.bs:(k + 1) * args.bs]
            for g in opt.param_groups:
                g["lr"] = args.lr * cosine_lr(step, total, 500)
            lg = logits(b).float()
            lab = D.qa[b]
            m = (lab >= 0) & organ_mask[b]
            loss = F.binary_cross_entropy_with_logits(lg[m], lab[m].float())
            if args.cons:
                p = torch.sigmoid(lg)
                loss = loss + args.lam3 * torch.stack([cons_loss(p[i], pcs) for i in range(len(b))]).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
        head.eval()
        _, v = evaluate("val")
        print(json.dumps({"epoch": ep, "val": v}), flush=True)
        if v["QA-macroF1"] > best:
            best = v["QA-macroF1"]; torch.save(head.state_dict(), out / "mlc_best.pt")
    head.load_state_dict(torch.load(out / "mlc_best.pt", weights_only=True)); head.eval()
    for split in ("val", "test"):
        recs, q = evaluate(split)
        if args.uttar_pred:
            planned = {json.loads(l)["uid"]: json.loads(l)["planned"]
                       for l in open(args.uttar_pred.format(split=split), encoding="utf-8")}
            for r in recs:
                r["planned"] = planned.get(r["uid"], [])
        with open(out / f"predictions_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, json.dumps(q))
    (out / "config.json").write_text(json.dumps(vars(args) | {"params": sum(p.numel() for p in head.parameters())}))


if __name__ == "__main__":
    main()
