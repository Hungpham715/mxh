"""Module-level fixture data for the fake graph (single source, never copied)."""

from __future__ import annotations

# Simulated Louvain communities for fake mode (real mode reads the offline SNA snapshot).
FAKE_AUTHOR_COMMUNITIES = {
    "author:an": ("0", "An Nguyen", 0.4),
    "author:binh": ("0", "Binh Tran", 0.3),
    "author:linh-a": ("1", "Linh Nguyen", 0.2),
}

AUTHORS = {
    "author:an": {"name": "An Nguyen", "identity_status": "verified"},
    "author:binh": {"name": "Binh Tran", "identity_status": "verified"},
    "author:linh-a": {"name": "Linh Nguyen", "identity_status": "verified"},
    "author:linh-b": {"name": "Linh Nguyen", "identity_status": "source_only"},
}

PAPERS = {
    "paper:rag": {
        "title": "Graph Evidence for NLP",
        "year": 2024,
        "url": "https://example.org/papers/rag",
        "abstract": (
            "This paper studies grounded question answering over a research graph "
            "and evaluates GraphRAG on NLPGraph Bench."
        ),
    },
    "paper:safety": {
        "title": "Safe Language Models",
        "year": 2025,
        "url": "https://example.org/papers/safety",
    },
    "paper:mt": {
        "title": "Neural Translation Paths",
        "year": 2023,
        "url": "https://example.org/papers/mt",
    },
    "paper:solo": {
        "title": "Solo Parsing Study",
        "year": 2025,
        "url": "https://example.org/papers/solo",
    },
}

INSTITUTIONS = {
    "inst:hust": "Hanoi University of Science and Technology",
    "inst:vnu": "Vietnam National University",
}

VENUES = {"venue:acl": "ACL", "venue:emnlp": "EMNLP"}

TOPICS = {
    "topic:retrieval": "Retrieval and RAG",
    "topic:safety_eval": "Safety and LLM evaluation",
}

METHODS = {
    "method:graphrag": "GraphRAG",
    "method:qwen": "Qwen",
}

DATASETS = {
    "dataset:nlpgraph-bench": "NLPGraph Bench",
    "dataset:safetybench": "SafetyBench",
}

TASKS = {
    "task:question-answering": "Question Answering",
    "task:safety-evaluation": "Safety Evaluation",
}

PAPER_AUTHORS = {
    "paper:rag": ["author:an", "author:binh"],
    "paper:safety": ["author:binh", "author:linh-a"],
    "paper:mt": ["author:an", "author:linh-a"],
    "paper:solo": ["author:linh-b"],
}

AFFILIATIONS = {
    ("author:an", "paper:rag"): "inst:hust",
    ("author:binh", "paper:rag"): "inst:vnu",
    ("author:binh", "paper:safety"): "inst:hust",
    ("author:linh-a", "paper:safety"): "inst:hust",
    ("author:linh-a", "paper:mt"): "inst:vnu",
}

PAPER_TOPICS = {"paper:rag": "topic:retrieval", "paper:safety": "topic:safety_eval"}

PAPER_VENUES = {
    "paper:rag": "venue:acl",
    "paper:safety": "venue:emnlp",
    "paper:mt": "venue:acl",
    "paper:solo": "venue:emnlp",
}

CITATIONS = {("paper:safety", "paper:rag")}

PAPER_METHODS = {
    "paper:rag": ["method:graphrag"],
    "paper:safety": ["method:qwen"],
}

PAPER_DATASETS = {
    "paper:rag": ["dataset:nlpgraph-bench"],
    "paper:safety": ["dataset:safetybench"],
}

PAPER_TASKS = {
    "paper:rag": ["task:question-answering"],
    "paper:safety": ["task:safety-evaluation"],
}

# Enrichment edge quality, as stored on real edges: (paper, node) -> (band, evidence).
# Topic edges have neither. Mixes bands so the hybrid expansion shows the LLM label.
_RAG_SENTENCE = "This paper studies grounded question answering over a research graph"
_BENCH_SENTENCE = "and evaluates GraphRAG on NLPGraph Bench."

EDGE_QUALITY: dict[tuple[str, str], tuple[str, list[str]]] = {
    ("paper:rag", "method:graphrag"): ("agreement", [_BENCH_SENTENCE]),
    ("paper:rag", "dataset:nlpgraph-bench"): ("rule_high", [_BENCH_SENTENCE]),
    ("paper:rag", "task:question-answering"): ("llm_extracted", [_RAG_SENTENCE]),
    ("paper:safety", "method:qwen"): ("llm_extracted", []),
    ("paper:safety", "dataset:safetybench"): ("rule_medium", []),
    ("paper:safety", "task:safety-evaluation"): ("llm_extracted", []),
}
