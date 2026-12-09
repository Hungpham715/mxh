"""CPU-capable sub-1B LLM extractor via local Ollama.

This is the "small LLM (<= 9B parameters) used for data processing" component of the project:
the same local model that powers the chatbot also performs entity/relation extraction over
the 1,091 abstracts, complementing the deterministic gazetteer baseline in extract_rules.py.

Robustness rules (small models deviate, so every output is validated):
- Ollama is called with a JSON Schema, think=false, temperature=0, and CPU-only inference by
  default (``num_gpu=0``).
- Entity surfaces and relation evidence must be verbatim substrings of the abstract
  (whitespace-normalized, case-insensitive). Anything else is dropped and counted, never kept.
- Relation endpoints must refer to surfaces the model itself extracted in the same response.
- Each result is cached by paper + model + extractor version. Changing a prompt/model can
  therefore never silently reuse an incompatible old response.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from src.common import log
from src.enrichment.schema import is_generic_surface
from src.enrichment.textutil import split_sentences, sentence_at


EXTRACTOR = "llm"
EXTRACTOR_VERSION = "sub1b-ollama-v2.1"
DEFAULT_MODEL = "qwen3.5:0.8b-q8_0"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"

# NOTE: v1.0 carried a few-shot example; the 0.6b model copied example entities ("SQuAD",
# "PAPER") into abstracts that never mentioned them (29 surface_not_in_abstract drops in a
# 20-paper pilot). v1.1 is example-free: schema + hard verbatim rules only. The validation
# layer below still catches any leftover hallucination.
SYSTEM_PROMPT = """You extract a high-recall knowledge graph from ONE NLP research abstract.
You receive ONE abstract. Return ONLY valid JSON matching this schema:
{"entities":[{"surface":"...","type":"method|dataset|task"}],
 "relations":[{"from_surface":"...","rel":"uses_method|addresses_task|evaluated_on|method_evaluated_on","to_surface":"...","evidence":"..."}]}

Rules:
- Copy every "surface" and every "evidence" VERBATIM from the given abstract. Never invent text, never reuse text from these instructions.
- Extract EVERY explicit, relevant item, including compared baselines and newly proposed items.
- "method" includes a named model/algorithm/framework and a specific technical technique such as a decoding, training, augmentation, or optimization method.
- "dataset" includes a named dataset, benchmark, corpus, or evaluation set.
- "task" includes a specific research/application task the paper addresses; include explicit task phrases even when they are not proper names.
- Copy the SHORTEST complete name span: remove surrounding prose and entity-kind suffixes such as "dataset", "benchmark", "framework", "method", "model", or "algorithm". If a long name contains an explicit parenthesized acronym, use the acronym as the surface.
- A dataset must be a named reusable data/evaluation resource. Languages, people, software tools, and generic phrases such as "public datasets" are not datasets.
- A method must be a reusable technical method. Do not label task names, error categories, pipeline stages, generic roles such as "teacher model"/"target model", or broad phrases such as "foundation models" as methods.
- A task must be a research objective evaluated or claimed by this paper. Do not label a language list, a data field, a stage name, a number of questions, or generic components such as retrieval/reasoning/composition unless the paper explicitly evaluates that component as a task.
- Do NOT extract generic words such as model, method, paper, data, parameters, system, approach, results, performance. Only proper names or established technical terms.
- Never output the literal word "PAPER". The paper subject is implicit and added by code.
- The "entities" list MUST contain every surface you reference in "relations".
- For uses_method / addresses_task / evaluated_on the subject is implicit: set from_surface to an empty string and to_surface to the entity surface.
- Emit one paper relation for every entity genuinely used, addressed, introduced, or evaluated by this paper. Do not link background-only mentions.
- method_evaluated_on connects a method surface (from_surface) to a dataset surface (to_surface) when the abstract says the method was evaluated/tested/benchmarked on that dataset.
- "evidence" must be exactly one sentence copied from the abstract that supports the relation.
- Re-read the whole abstract once for missed methods, datasets, and tasks before returning. Empty lists are valid only when none are explicit."""

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "surface": {"type": "string"},
                    "type": {"type": "string", "enum": ["method", "dataset", "task"]},
                },
                "required": ["surface", "type"],
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "from_surface": {"type": "string"},
                    "rel": {
                        "type": "string",
                        "enum": [
                            "uses_method",
                            "addresses_task",
                            "evaluated_on",
                            "method_evaluated_on",
                        ],
                    },
                    "to_surface": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["from_surface", "rel", "to_surface", "evidence"],
            },
        },
    },
    "required": ["entities", "relations"],
}

# The 0.6b model does not follow the type enum perfectly (observed: "model", "benchmark").
# Map known synonyms; unknown types are dropped and counted.
_TYPE_MAP = {
    "method": "method", "model": "method", "approach": "method", "technique": "method",
    "architecture": "method", "framework": "method", "algorithm": "method",
    "dataset": "dataset", "benchmark": "dataset", "corpus": "dataset", "data": "dataset",
    "evaluation_set": "dataset", "evaluationset": "dataset",
    "task": "task", "application": "task", "problem": "task",
}
_REL_MAP = {
    "uses_method": "USES_METHOD", "use_method": "USES_METHOD", "uses": "USES_METHOD",
    "addresses_task": "ADDRESSES_TASK", "address_task": "ADDRESSES_TASK", "addresses": "ADDRESSES_TASK",
    "evaluated_on": "EVALUATED_ON", "evaluates_on": "EVALUATED_ON", "evaluate_on": "EVALUATED_ON",
    "method_evaluated_on": "METHOD_EVALUATED_ON",
    "method_evaluated_on_dataset": "METHOD_EVALUATED_ON",
}
# For paper-anchored relations, the relation type determines the entity type of the target.
# Used to rescue endpoints the model referenced in relations but forgot to list as entities.
_INFERRED_TARGET_TYPE = {"USES_METHOD": "method", "EVALUATED_ON": "dataset", "ADDRESSES_TASK": "task"}
