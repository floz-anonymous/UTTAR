"""LLM induction of a question schema and knowledge graph from training reports only (rebuttal R1-W2).

The model (Qwen2.5-32B-Instruct in the response) is served behind any OpenAI-compatible endpoint, e.g. vLLM:
  vllm serve Qwen/Qwen2.5-32B-Instruct
  python uttar/induce_schema.py --kmve $KMVE --organ Thyroid --endpoint http://localhost:8000/v1 --out resources/induced_thyroid.json
No hand-built resource (schema, cue lists, KG) is shown to the model. The prompts are in resources/induction_prompts.md.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_cases

PROMPTS = Path(__file__).resolve().parent.parent / "resources" / "induction_prompts.md"


def section(name):
    text = PROMPTS.read_text(encoding="utf-8")
    return text.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0].strip()


def ask(client, model, prompt):
    r = client.chat.completions.create(model=model, temperature=0.0, messages=[{"role": "user", "content": prompt}],
                                       response_format={"type": "json_object"})
    return json.loads(r.choices[0].message.content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmve", required=True)
    ap.add_argument("--organ", choices=["Breast", "Thyroid", "Liver"], required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--n-reports", type=int, default=400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from openai import OpenAI
    client = OpenAI(base_url=args.endpoint, api_key="none")
    reports = sorted({c["report"] for c in load_cases(args.kmve) if c["split"] == "train" and c["organ"] == args.organ})
    sample = "\n".join(random.Random(0).sample(reports, min(args.n_reports, len(reports))))
    schema = ask(client, args.model, section("Schema").replace("{ORGAN}", args.organ).replace("{REPORTS}", sample))
    cues = ask(client, args.model, section("Cues").replace("{SCHEMA}", json.dumps(schema, ensure_ascii=False))
               .replace("{REPORTS}", sample))
    kg = ask(client, args.model, section("Graph").replace("{SCHEMA}", json.dumps(schema, ensure_ascii=False)))
    Path(args.out).write_text(json.dumps({"organ": args.organ, "model": args.model, "schema": schema, "cues": cues,
                                          "kg": kg}, indent=1, ensure_ascii=False))
    print("slots:", len(schema.get("slots", [])), "nodes:", len(kg.get("nodes", [])), "edges:", len(kg.get("edges", [])))


if __name__ == "__main__":
    main()
