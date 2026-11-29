"""Rebuttal analyses from the prediction files of infer.py / mlc.py (no GPU needed).

  python uttar/analysis.py --kmve $KMVE --pred runs/uttar/predictions_test.jsonl [--val runs/uttar/predictions_val.jsonl]
                           [--doppler runs/doppler.json] --out runs/uttar/analysis_test.json

Reports, for UTTAR and for answers copied from the draft (no verifier):
  per-slot-group recall / FNR / precision (R2-W4a), automated hallucination with 95% Wilson CIs (R2-W3),
  planner coverage and end-to-end recall counting planner omissions as misses (R2-W4b, R3-C2),
  threshold sweep and validation-tuned per-slot thresholds (R2-W4c), abstention bands and the parent-filter
  propagation audit (R3-W2), frequency-binned macro-AUPRC / AUROC (R1-W3), ECE, duplicate vs unique test reports
  (R1-W1) and the blood-flow split by colour-Doppler availability (R3-C2).
Auto Hall.% = share of evaluated QA pairs answered Yes whose reference-extracted label is No.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_cases
from schema import PARENT_CHILD, PRESENCE, apply_parent_filter, apply_soft_parent_filter, extract

FLOW = {"B_nodule_flow", "T_nodule_flow", "T_gland_flow_increased"}
HIGH_RISK = ("_calc", "_boundary_clear", "_shape_regular")  # calcification, unclear boundary, irregular shape


def group(q):
    if q in PRESENCE:
        return "presence"
    for key, g in (("_calc", "calcification"), ("_flow", "flow"), ("_boundary", "boundary"), ("_shape", "shape"),
                   ("_ln", "lymph node / gland"), ("gland", "lymph node / gland"), ("hypo", "echo type"),
                   ("anechoic", "echo type"), ("mixed", "echo type"), ("iso_hyper", "echo type"), ("_hyper", "echo type")):
        if key in q:
            return g
    return "other"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * p, 2), round(100 * (c - h), 2), round(100 * (c + h), 2))


def prf(pairs):
    """pairs: list of (gold, pred) with pred in {0, 1}."""
    g = np.array([a for a, _ in pairs]); p = np.array([b for _, b in pairs])
    tp = int(((g == 1) & (p == 1)).sum()); fp = int(((g == 0) & (p == 1)).sum()); fn = int(((g == 1) & (p == 0)).sum())
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return {"recall": round(R, 3), "FNR": round(1 - R, 3), "precision": round(P, 3),
            "F1": round(2 * P * R / (P + R), 3) if P + R else 0.0,
            "auto_hall": wilson(fp, len(pairs)), "n": len(pairs)}


def ece(probs, labels, bins=15):
    probs, labels = np.asarray(probs), np.asarray(labels)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (probs > a) & (probs <= b)
        if m.any():
            e += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return round(float(e), 4)


def gold_answers(rec, thr):
    """Verifier answers on the reference-instantiated questions (paper protocol), hard filter."""
    return apply_parent_filter({q: int(p >= thr.get(q, 0.5)) for q, p in rec["gold_p"].items()})


def copy_answers(rec):
    """No verifier: answers copied from the draft (extractor on R̂int); unstated findings count as not asserted."""
    d = extract(rec["report_int"], rec["organ"])
    return {q: d.get(q, 0) for q in rec["gold_qa"]}


PLANNED_ONLY = False


def slot_pairs(recs, answer_fn):
    out = defaultdict(list)
    for r in recs:
        a = answer_fn(r)
        for q, g in r["gold_qa"].items():
            if q in a and (not PLANNED_ONLY or q in r.get("planned", ())):
                out[q].append((g, a[q]))
    return out


def by_group(sp):
    agg = defaultdict(list)
    for q, pairs in sp.items():
        agg[group(q)] += pairs
    res = {g: prf(v) for g, v in sorted(agg.items())}
    res["all slots"] = prf([x for v in sp.values() for x in v])
    return res


def end_to_end(recs, thr, copy=False):
    """Coverage over reference-instantiated questions; recall over reference positives, where a positive counts as
    found only when the planner asked its question and the system answered Yes (planner omissions = misses)."""
    asked = inst = pos = hit = fp = n_ans = 0
    for r in recs:
        ans = (extract(r["report_int"], r["organ"]) if copy else apply_parent_filter(
            {q: int(p >= thr.get(q, 0.5)) for q, p in r["p"].items()}))
        planned = set(r["planned"])
        for q, g in r["gold_qa"].items():
            inst += 1; asked += q in planned
            if g == 1:
                pos += 1; hit += q in planned and ans.get(q, 0) == 1
            if q in planned:
                n_ans += 1; fp += g == 0 and ans.get(q, 0) == 1
    return {"planner_coverage": round(asked / inst, 4), "end_to_end_recall": round(hit / pos, 4),
            "end_to_end_omission": round(1 - hit / pos, 4), "auto_hall": wilson(fp, n_ans)}


def abstention(recs, bands=((0.5, 0.5), (0.40, 0.60), (0.35, 0.65))):
    out = {}
    for lo, hi in bands:
        dec, tot = [], 0
        for r in recs:
            a3 = apply_soft_parent_filter(r["gold_p"], lo, hi) if lo < hi else gold_answers(r, {})
            for q, g in r["gold_qa"].items():
                if q in a3:
                    tot += 1
                    if a3[q] is not None:
                        dec.append((g, a3[q]))
        out[f"[{lo:.2f},{hi:.2f}]"] = {"decided_coverage": round(len(dec) / tot, 4)} | prf(dec)
    return out


def propagation(recs):
    """Children with p_child >= 0.5 forced to No by a parent with p_parent < 0.5 (hard filter)."""
    n_child = flips = harmful = harmful_soft = 0
    for r in recs:
        p, g = r["gold_p"], r["gold_qa"]
        soft = apply_soft_parent_filter(p)
        for par, ch in PARENT_CHILD:
            if ch not in p:
                continue
            n_child += 1
            if par in p and p[ch] >= 0.5 and p[par] < 0.5:
                flips += 1
                harmful += g.get(ch) == 1
                harmful_soft += g.get(ch) == 1 and soft.get(ch) == 0
    return {"child_questions": n_child, "flips": flips, "beneficial": flips - harmful, "harmful": harmful,
            "harmful_pct": round(100 * harmful / max(n_child, 1), 2),
            "harmful_soft_gating": harmful_soft, "harmful_soft_pct": round(100 * harmful_soft / max(n_child, 1), 2)}


def tune_thresholds(val_recs, beta=2.0, grid=np.arange(0.20, 0.51, 0.05)):
    """Sensitivity-oriented per-slot threshold on validation: maximise F_beta (beta = 2 weights recall)."""
    sp = defaultdict(list)
    for r in val_recs:
        for q, p in r["gold_p"].items():
            sp[q].append((r["gold_qa"][q], p))
    thr = {}
    for q, v in sp.items():
        g = np.array([a for a, _ in v]); p = np.array([b for _, b in v])
        best = (-1, 0.5)
        for t in grid:
            yhat = p >= t
            tp = (yhat & (g == 1)).sum(); fp = (yhat & (g == 0)).sum(); fn = (~yhat & (g == 1)).sum()
            f = (1 + beta ** 2) * tp / max((1 + beta ** 2) * tp + beta ** 2 * fn + fp, 1)
            best = max(best, (f, round(float(t), 2)))
        thr[q] = best[1]
    return thr


def sweep(recs, slots, grid=(0.5, 0.45, 0.4, 0.35, 0.3)):
    res = {}
    for t in grid:
        thr = {q: t for q in {q for r in recs for q in r["gold_p"]} if any(q.endswith(s) for s in slots)}
        sp = slot_pairs(recs, lambda r: gold_answers(r, thr))
        res[str(t)] = prf([x for q, v in sp.items() if q in thr for x in v])
    return res


def freq_bins(recs, train_cases):
    pos, cnt = defaultdict(int), defaultdict(int)
    for c in train_cases:
        for q, a in c["qa"].items():
            cnt[q] += 1; pos[q] += a
    share = {q: pos[q] / max(cnt[q], 1) for q in cnt}
    bins = {"common (>20%)": [], "medium (5-20%)": [], "rare (<5%)": []}
    for q, s in share.items():
        bins["common (>20%)" if s > 0.2 else "medium (5-20%)" if s >= 0.05 else "rare (<5%)"].append(q)
    out = {}
    for name, qs in bins.items():
        ap_, au = [], []
        for q in qs:
            v = [(r["gold_qa"][q], r["gold_p"][q]) for r in recs if q in r["gold_p"]]
            g = [a for a, _ in v]
            if 0 < sum(g) < len(g):
                ap_.append(average_precision_score(g, [b for _, b in v])); au.append(roc_auc_score(g, [b for _, b in v]))
        out[name] = {"slots": len(qs), "macro_AUPRC": round(float(np.mean(ap_)), 3) if ap_ else None,
                     "macro_AUROC": round(float(np.mean(au)), 3) if au else None,
                     "prevalence": round(float(np.mean([share[q] for q in qs])), 3) if qs else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmve", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--val", default="", help="validation predictions, for per-slot threshold tuning")
    ap.add_argument("--doppler", default="", help="json {uid: true|false} from scripts/check_doppler.py --per-study")
    ap.add_argument("--planned-only", action="store_true", help="score only questions the UTTAR planner asked")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global PLANNED_ONLY
    PLANNED_ONLY = args.planned_only
    cases = load_cases(args.kmve)
    train = [c for c in cases if c["split"] == "train"]
    recs = [json.loads(l) for l in open(args.pred, encoding="utf-8")]
    thr = tune_thresholds([json.loads(l) for l in open(args.val, encoding="utf-8")]) if args.val else {}
    probs = [p for r in recs for p in r["gold_p"].values()]
    labels = [r["gold_qa"][q] for r in recs for q in r["gold_p"]]
    train_reports = {c["report"] for c in train}
    test_count = defaultdict(int)
    for r in recs:
        test_count[r["report"]] += 1
    dup = {r["uid"] for r in recs if r["report"] in train_reports or test_count[r["report"]] > 1}
    has_draft = "report_int" in recs[0]  # UTTAR predictions; MLC predictions have no draft or planner output
    res = {
        "n_studies": len(recs), "ECE": ece(probs, labels),
        "per_slot_group": {"system": by_group(slot_pairs(recs, lambda r: gold_answers(r, {})))},
        "abstention": abstention(recs), "parent_filter_propagation": propagation(recs),
        "threshold_sweep": {"calcification": sweep(recs, ("_calc",)), "high_risk": sweep(recs, HIGH_RISK)},
        "frequency_bins": freq_bins(recs, train),
        "duplicate_vs_unique": {"duplicate": len(dup), "unique": len(recs) - len(dup),
                                "unique_uids": [r["uid"] for r in recs if r["uid"] not in dup]},
    }
    if has_draft:
        res["per_slot_group"]["no_verifier"] = by_group(slot_pairs(recs, copy_answers))
        res["end_to_end"] = {"no_verifier": end_to_end(recs, {}, copy=True), "uttar": end_to_end(recs, {})}
    if thr:
        res["tuned_thresholds"] = thr
        res["tuned"] = {"per_slot_group": by_group(slot_pairs(recs, lambda r: gold_answers(r, thr)))}
        if has_draft:
            res["tuned"]["end_to_end"] = end_to_end(recs, thr)
        Path(args.out).with_name("thresholds.json").write_text(json.dumps(thr, indent=1))
    if args.doppler:
        dop = json.loads(Path(args.doppler).read_text())
        for name, keep in (("with_doppler_frame", True), ("bmode_only", False)):
            sub = [r for r in recs if dop.get(r["uid"], False) == keep]
            sp = slot_pairs(sub, lambda r: gold_answers(r, {}))
            res.setdefault("flow_by_doppler", {})[name] = {"studies": len(sub)} | prf([x for q in FLOW for x in sp.get(q, [])])
        sp_all = slot_pairs(recs, lambda r: gold_answers(r, {}))
        res["f1_excluding_flow"] = prf([x for q, v in sp_all.items() if q not in FLOW for x in v])
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "duplicate_vs_unique"}, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
