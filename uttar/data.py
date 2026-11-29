"""KMVE cases, tokenisers and cached frozen image features for UTTAR."""
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import AddedToken
from transformers import AutoModel, AutoTokenizer

from schema import QUESTIONS, extract

ORGANS = [("Breast", "new_Mammary2.json", "Mammary_report"),
          ("Thyroid", "new_Thyroid2.json", "Thyroid_report"),
          ("Liver", "new_Liver2.json", "Liver_report")]
# Frozen text encoder f_t, chosen by report language (Sec. 2.2): bge-base-zh for the Chinese KMVE reports and
# BioClinicalBERT for English reports. f_t is frozen; its outputs are pre-computed once.
TEXT_MODEL = "BAAI/bge-base-zh-v1.5"          # 21,128-token vocabulary, d_t = 768
TEXT_TOKENIZER = TEXT_MODEL
TEXT_MODEL_EN = "emilyalsentzer/Bio_ClinicalBERT"
PLACEHOLDERS = ["_2DS_", "_3DS_", "_SCM_", "_SMM_", "_Loc_", "_LocR_", "_r_"]
QSEP = "；"  # full-width semicolon between planned questions (Appendix D)
MAX_REPORT = 256
MAX_PLAN = 320


def load_cases(root):
    """All KMVE cases with their official split, report, image paths and extracted QA targets."""
    root = Path(root)
    cases = []
    for organ, js, folder in ORGANS:
        j = json.load(open(root / js, encoding="utf-8-sig"))
        for split in ("train", "val", "test"):
            for e in j[split]:
                report = re.sub(r"\s+", "", e["finding"])  # KMVE reports have stray trailing spaces
                cases.append({"organ": organ, "split": split, "uid": e["uid"], "report": report,
                              "paths": [str(root / folder / p) for p in e["image_path"]],
                              "qa": extract(report, organ)})
    return cases


def ft_tokenizer():
    """Tokenizer of the frozen text encoder f_t (unchanged xlm-roberta-base vocabulary)."""
    return AutoTokenizer.from_pretrained(TEXT_TOKENIZER)


def ft_model():
    return AutoModel.from_pretrained(TEXT_MODEL)


def plan_target(qa):
    """Serialised question list C* (schema order, Chinese templates) for one case's instantiated questions."""
    return QSEP.join(q.zh for q in QUESTIONS if q.qid in qa)


class DecTokenizer:
    """Shared f_dec / f_plan vocabulary (Sec. 2.3, Appendix D).

    The vocabulary of f_t (bge-base-zh, 21,128 tokens) extended by 24 tokens: the 7 KMVE de-identification
    placeholders and the strings of the training reports that the base vocabulary maps to [UNK] (17 on KMVE,
    e.g. "CDFI"). Output layer = the full 21,152-token vocabulary.
    """

    def __init__(self, train_reports):
        self.tok = ft_tokenizer()
        self.tok.add_tokens([AddedToken(p, normalized=False) for p in PLACEHOLDERS])
        unk = set()
        for r in train_reports:
            enc = self.tok(r, add_special_tokens=False, return_offsets_mapping=True)
            for i, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
                if i == self.tok.unk_token_id:
                    unk.add(r[a:b])
        self.tok.add_tokens([AddedToken(w, normalized=False) for w in sorted(unk)])
        self.added = PLACEHOLDERS + sorted(unk)
        self.pad, self.bos, self.eos = self.tok.pad_token_id, self.tok.cls_token_id, self.tok.sep_token_id
        self.unk = self.tok.unk_token_id
        self.vocab_size = len(self.tok)

    def encode(self, text, max_len):
        ids = self.tok(text, add_special_tokens=False)["input_ids"][: max_len - 2]
        return [self.bos] + ids + [self.eos]

    def decode(self, ids, report=True):
        out = []
        for i in ids:
            if i == self.eos:
                break
            if i in (self.pad, self.bos):
                continue
            out.append(i)
        return self.tok.decode(out, skip_special_tokens=True).replace(" ", "")  # KMVE text contains no spaces


def image_index(cases):
    paths = sorted({p for c in cases for p in c["paths"]})
    return {p: i for i, p in enumerate(paths)}


def load_patch_tokens(cache_dir):
    cache_dir = Path(cache_dir)
    feats = np.load(cache_dir / "patch_tokens.npy", mmap_mode="r")
    index = json.loads((cache_dir / "patch_index.json").read_text())
    return feats, index
