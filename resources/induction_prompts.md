# Prompts for schema and knowledge-graph induction (rebuttal R1-W2)

The model receives only training reports of one organ and these instructions. `{...}` fields are filled by
`uttar/induce_schema.py`. Answers are JSON.

## Schema
You are a sonographer. Below are de-identified {ORGAN} ultrasound reports, one per line. Propose the clinical
findings these reports state often enough to be checked in every study. For each finding return a Yes/No question
in Chinese and English, its parent finding when it is an attribute of another finding (e.g. the echogenicity of a
nodule has the parent "nodule present"), and merge values that the reports rarely distinguish.
Return {"slots": [{"id", "zh", "en", "parent"}]}.
Reports:
{REPORTS}

## Cues
For each slot of this schema, list the Chinese words or phrases that state the finding as present, and the cues
that negate it (e.g. 未见). Return {"cues": {slot_id: {"positive": [...], "negative": [...]}}}.
Schema: {SCHEMA}
Reports:
{REPORTS}

## Graph
Build a small clinical knowledge graph for this schema. Nodes are typed (anatomy, finding, appearance, morphology)
with an English name and the Chinese surface form; edges are typed (has-finding, has-appearance, has-morphology).
Give every finding and appearance node a one-sentence definition (an evidence node linked by supported-by).
Return {"nodes": [{"name", "type", "zh", "text"?}], "edges": [{"head", "rel", "tail"}]}.
Schema: {SCHEMA}
