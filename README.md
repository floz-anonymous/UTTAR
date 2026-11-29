# UTTAR: Query-Guided Ultrasound Visual–Textual Alignment with Structured Reasoning for QA-Style Report Generation

Code for an anonymous ACL Rolling Review submission. Please do not redistribute during the review period.

## Overview

UTTAR casts ultrasound report generation as **finding-level verification**. The report is a set of clinical Yes/No questions; each answer is decided by a verifier from question-conditioned image evidence and retrieved clinical knowledge, independently of the draft text, and only verified answers reach the report.

- **Stage 1 (alignment).** A frozen Ultrasound-CLIP ViT-B/16 encoder produces patch tokens. A Clinical Q-Former (32 learnable clinical queries) summarises them into query tokens, aligned with the paired report by a global contrastive loss, a token-level (late-interaction) loss and an image–text matching loss with same-organ hard negatives. Identical reports are masked from the negatives.
- **Stage 2 (drafting and planning).** A decoder writes an intermediate report R̂int; a planner maps it to the study's schema questions.
- **Stage 3 (verification).** For each question, the verifier answers from question-conditioned visual evidence and a GraphRAG subgraph of a clinical knowledge graph. A parent–child consistency loss and filter link attribute questions to their finding. A template realizer writes the QA-style report with its evidence.

## Repository structure

```
uttar/
├── data.py            KMVE loading, text encoders, decoder vocabulary, cached-feature access
├── schema.py          52 bilingual Yes/No questions, 25 parent–child pairs, rule-based extractor E,
│                      hard and soft (uncertainty-aware) parent filters, optional side questions
├── kg.py              clinical knowledge graph and question-specific GraphRAG retrieval
├── model.py           Q-Former, projections, ITM head, decoder / planner, verifier, consistency loss
├── cache_features.py  frozen Ultrasound-CLIP patch tokens for all images (run once)
├── train.py           Phase A (alignment) and Phase B (generation + verification); validation selection
├── infer.py           draft, questions, verified answers (binary and three-way), QA-style report with evidence
├── render_qa.py       verified answers written as Chinese report text, for text metrics
├── baselines.py       copy-a-training-report baselines (majority, nearest neighbour)
├── evaluate.py        NLG, clinical efficacy, entity-level NLI, BERTScore, QA, significance tests
├── metrics.py         metric implementations shared by train.py and evaluate.py
├── analysis.py        recall/FNR, automated hallucination with CIs, coverage, thresholds, abstention,
│                      parent-filter audit, frequency-binned AUPRC, duplicate vs unique, Doppler split
├── mlc.py             direct multi-label classifiers over the same Z_v (no draft, planner or KG)
├── external.py        DDTI and BUS-BRA evaluation: answers and evidence localisation
└── induce_schema.py   LLM induction of schema, cues and knowledge graph from training reports
resources/
├── kg_kmve.json            curated knowledge graph of the paper (see "Knowledge graph")
└── induction_prompts.md    prompts for induce_schema.py
scripts/
├── run_kmve.sh        main pipeline end to end
├── run_rebuttal.sh    additional analyses (direct classifiers, external sets, thresholds, abstention)
└── check_doppler.py   colour-Doppler content of the KMVE frames
```

## Requirements

- Linux and one NVIDIA GPU (we used a single 48 GB GPU).
- Python 3.12, PyTorch 2.x with CUDA; Java (any recent JRE) for the METEOR scorer of `pycocoevalcap`.

```bash
conda create -n uttar python=3.12 openjdk=17 -c conda-forge
conda activate uttar
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # pick the wheel for your CUDA
pip install -r requirements.txt
```

## Data

### KMVE (training and main evaluation)

KMVE (IEEE Transactions on Medical Imaging, 2025) covers breast, thyroid and liver/upper-abdomen examinations: each case has two de-identified frames selected by the reporting physician and a Chinese findings report. Sizes and positions are replaced by placeholders (`_2DS_`, `_3DS_`, `_SCM_`, `_SMM_`, `_Loc_`, `_LocR_`, `_r_`) in the release itself. Obtain it from its official release under its terms of use; we do not redistribute data.

```
<KMVE_ROOT>/
├── new_Mammary2.json   new_Thyroid2.json   new_Liver2.json    # official splits with reports
├── Mammary_report/     Thyroid_report/     Liver_report/      # images
└── key_technical_words.txt                                    # jieba user dictionary of the KMVE evaluation
```

We use the official, patient-disjoint 7:1:2 split unchanged (cases):

| Organ | Train | Validation | Test | Total | Schema questions |
|---|---:|---:|---:|---:|---:|
| Breast | 2,458 | 352 | 703 | 3,513 | 13 |
| Thyroid | 1,719 | 246 | 492 | 2,457 | 15 |
| Liver (upper abdomen) | 975 | 140 | 279 | 1,394 | 24 |
| **Total** | **5,152** | **738** | **1,474** | **7,364** | **52** |

- The validation split is used for checkpoint and threshold selection only; the test split is evaluated once.
- 40–55% of KMVE reports are verbatim duplicates of another report. Identical reports are masked from the contrastive negatives, and `evaluate.py` / `analysis.py` report results separately for duplicate and unique test reports.
- Answers are extracted from the reports by the rule-based extractor E: stated → Yes, explicitly negated → No, unmentioned → not instantiated. These are automatic labels; a sonographer-checked gold subset is used to verify them (paper, Table 14).

### US-Reports (zero-shot)

259 English studies; the 117 whole-abdomen and 6 breast studies describe schema organs and are evaluated. Reports are encoded with BioClinicalBERT and mapped to the KMVE entity sets with an English version of the lexicon. The KMVE-trained model is used unchanged: the draft is written in Chinese, the planner maps it to language-independent schema IDs, and the realizer prints the English templates of the bilingual schema.

### DDTI and BUS-BRA (external labelled sets)

Public datasets without free-text reports; they test the verified answers and the evidence regions (`uttar/external.py`). DDTI: XML labels (composition, echogenicity, margins, calcifications) and lesion polygons, mapped to six thyroid attribute slots. BUS-BRA: `bus_data.csv`, images and lesion masks; every image contains a lesion, so presence recall is reported.

### Knowledge graph

The paper's curated graph (211 typed nodes: 71 breast, 64 thyroid, 76 liver; 486 edges; one- or two-sentence definitions written for this work from standard reporting references) is read from `resources/kg_kmve.json`. Without that file, `kg.py` builds a compact lexicon graph from the training reports as a fallback. The graph and the realizer templates use the training split only.

## Usage

```bash
export KMVE=/path/to/KMVE_ROOT
export UCLIP=/path/to/ultrasound_clip_checkpoint.pt
bash scripts/run_kmve.sh                                    # main pipeline; outputs in runs/
DDTI=/path/to/DDTI BUSBRA=/path/to/BUS-BRA bash scripts/run_rebuttal.sh   # additional analyses
```

Step by step:

```bash
python uttar/cache_features.py --kmve $KMVE --ckpt $UCLIP --out runs/cache            # frozen patch tokens
python uttar/train.py --kmve $KMVE --patch-cache runs/cache --out runs/uttar --seed 0  # Phase A + B (seeds 0, 1, 2)
for S in val test; do
  python uttar/infer.py --kmve $KMVE --patch-cache runs/cache --run runs/uttar --split $S
  python uttar/render_qa.py --kmve $KMVE --pred runs/uttar/predictions_$S.jsonl
done
python uttar/baselines.py --kmve $KMVE --ckpt $UCLIP --split test --out runs/baselines
python uttar/evaluate.py --kmve $KMVE --pred runs/uttar/predictions_test.jsonl \
       --baseline runs/baselines/predictions_test.jsonl --out runs/uttar/eval_test.json
python uttar/analysis.py --kmve $KMVE --pred runs/uttar/predictions_test.jsonl \
       --val runs/uttar/predictions_val.jsonl --out runs/uttar/analysis_test.json
```

Each line of `predictions_<split>.jsonl` holds the draft, the planned questions, the verifier probabilities, the paper's binary answers (threshold 0.5, hard parent filter), the three-way answers (Yes / No / Uncertain for 0.40 < p < 0.60, soft parent filter), the QA-style report with image regions and knowledge-graph triples, and the verifier probabilities on the reference-instantiated questions.

## Hyper-parameters (paper, Appendix K)

| | Value |
|---|---|
| Image encoder f_v | Ultrasound-CLIP ViT-B/16 (BiomedCLIP architecture), frozen; N = 196 patch tokens per frame, d_v = 768 |
| Text encoder f_t | bge-base-zh (Chinese) / BioClinicalBERT (English), frozen; L = 256 |
| Q-Former | M = 32 queries, L_Q = 6 blocks, d_q = 512, 8 heads, cross-attention in every block, frame-slot embedding |
| Shared space | d = 256, τ = 0.07; g_v, g_t: single linear layers without bias |
| Decoder f_dec / planner f_plan | 3-layer pre-norm Transformer decoders, d_model = 512, 8 heads; vocabulary of bge-base-zh (21,128) + 24 added tokens (7 placeholders, 17 [UNK] strings) |
| Verifier f_ver | question-conditioned cross-attention (W_q, W_k, W_v ∈ R^{d×d}) + 4-layer pre-norm Transformer encoder (d = 256, 8 heads) |
| GraphRAG | κ = 3 seed nodes, 2-hop expansion, ρ = 12 nodes |
| Loss weights | λ1 = λ2 = 1, λ3 = 0.3 |
| Phase A | 30 epochs, batch 128, AdamW (β = 0.9, 0.98; wd 0.05), lr 2e-4, 500 warm-up steps, cosine decay; 8 same-organ hard negatives per positive, sampled ∝ exp(s/τ), excluding identical reports |
| Phase B | 25 epochs, batch 64, lr 1e-4 (f_dec, f_plan, question-conditioned attention, f_ver), 1e-5 (Q-Former, g_v); g_t frozen; teacher forcing |
| Selection | Phase A: validation alignment loss; Phase B: mean of validation BLEU-4 and answer macro-F1 |
| Inference | greedy decoding; Yes iff p ≥ 0.5; parent–child filter |
| Seeds | 0, 1, 2 (all reported numbers are means) |

## Compute

One Phase A run takes about 6 h and one Phase B run about 4 h per organ on a single 48 GB GPU. Per-study inference latency is about 212 ms (batch 1, two frames), of which the verifier takes about 38 ms. `train.py` logs the parameter count of every trainable module at the start of Phase B.

## Additional analyses (author response)

| Script | What it reports |
|---|---|
| `analysis.py` | per-slot-group recall / FNR / precision; automated hallucination rate with 95% Wilson CIs and N; planner coverage and end-to-end recall (planner omissions count as misses); threshold sweep and validation-tuned per-slot thresholds; abstention bands; parent-filter false-negative propagation (hard vs soft gating); macro-AUPRC / AUROC by training frequency; ECE; duplicate vs unique test reports; blood-flow results with and without a colour-Doppler frame |
| `mlc.py` | direct multi-label classifiers over the same Z_v: pooled MLP, slot-query head (verifier capacity), slot-query + L_cons and filter; `--share-slots --train-organs` for leave-one-organ-out |
| `external.py` | DDTI and BUS-BRA, zero-shot and with the verifier fine-tuned (70/10/20 patient split); pointing accuracy and IoU of the evidence maps |
| `induce_schema.py` | schema, cue lists and knowledge graph induced by an open LLM from training reports only |
| `scripts/check_doppler.py` | share of colour-Doppler frames per organ and per-study flags |
| `UTTAR_SIDE=1` | adds the side questions (`B_nodule_right`, `T_nodule_right`) to the schema for training and evaluation |

Definitions. *Auto Hall.%*: share of evaluated QA pairs answered Yes whose reference-extracted label is No. *Expert Hall.%*: blinded sonographer judgement with image and reference (paper, Section 3.4); it is not computed by this code.

## Reproducibility notes

- No choice (checkpoint, threshold, loss weight, template) is made on the test split.
- Frozen encoder outputs are cached once; there is no data augmentation.
- GPU non-determinism can cause small differences between runs with the same seed.
