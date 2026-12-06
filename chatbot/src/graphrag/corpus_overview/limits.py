"""Global (corpus-level) questions: community-based summary of the whole corpus.

Why this module exists
----------------------
Questions such as "Các chủ đề nghiên cứu chính trong toàn bộ corpus là gì?" or "What are the
main themes across these papers?" name no entity. Every other route answers from ONE linked
node, and the fallbacks (concept linking, hybrid search) are top-k: they read the few papers
closest to the question. The answer to a global question is spread over the whole corpus, so
top-k retrieval finds nothing useful and the chatbot used to refuse or ask for a name.

What it does (the idea of Microsoft GraphRAG "global search", done deterministically)
-------------------------------------------------------------------------------------
1. `detect_global_question` (pure code, no LLM): decide whether the question is corpus-level
   and which part the user cares about most (themes, communities, or trends).
2. The repository reads every paper once with its Task/Method/Topic labels and author ids
   (one reviewed read-only Cypher template, `corpus_papers`).
3. `build_overview`:
   - assigns each paper to a Louvain co-authorship community (the community most of its
     authors belong to; communities come from the offline SNA snapshot also used by Atlas);
   - "map": builds a short report per large community (size, years, main tasks/methods,
     central authors, representative papers);
   - "reduce": ranks themes over the whole corpus by paper count AND by how many large
     communities work on them, and computes year-over-year trends.
4. `compose_overview_answer` writes the Vietnamese answer from those numbers only.

Pattern classification: community detection + per-community summaries + a reduce step is the
published GraphRAG approach (industry/research pattern). Doing the map/reduce with counting
code instead of LLM calls is a custom choice for this project: the local 0.6B model cannot
summarise hundreds of communities reliably, and every number here stays verifiable.
"""

from __future__ import annotations

# --- Map / reduce ------------------------------------------------------------------------

TOP_THEMES = 8
TOP_COMMUNITIES = 6
LARGE_COMMUNITIES = 20  # breadth is measured over this many largest communities
MIN_TREND_PAPERS = 15  # themes smaller than this are too noisy for a trend
TOP_TRENDS = 3
# A label seen on one paper of a community is often extraction noise (observed live: Task
# "502", Method "17.5K queries"); a community's focus lists only labels on 2+ of its papers.
MIN_COMMUNITY_LABEL_PAPERS = 2
