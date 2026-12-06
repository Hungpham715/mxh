"""Concept linking: find the graph Task/Method/Dataset/Topic node a free-text question is about.

Used when the question names no catalog entity (for example "giảm ảo giác của LLM" while the
graph calls it "Hallucination Detection"). Matching the question against node *names* works
poorly here: Vietnamese questions vs short English names, and many noisy one-paper nodes.
Instead the papers vote (custom choice, measured on real data before adoption):

1. Embed the question and take the nearest papers by abstract chunk (vector index).
2. Read which concept nodes those seed papers connect to in the graph.
3. A node wins only when enough seed papers share it (votes) and the seeds are a real share
   of the node's own papers (specificity), so corpus-wide labels like "Large language models"
   never win. Otherwise no node is chosen and the caller falls back to hybrid search.

The chosen node is then answered by the normal read-only catalog template (`*_papers`), so the
answer lists every paper the graph labels with that node, not only the seed papers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from graphrag.embeddings import EmbeddingProvider
from graphrag.models import IntentName

# Graph label -> catalog intent that lists the papers of that node.
CONCEPT_INTENTS: dict[str, IntentName] = {
    "Task": IntentName.TASK_PAPERS,
    "Method": IntentName.METHOD_PAPERS,
    "Dataset": IntentName.DATASET_PAPERS,
    "Topic": IntentName.TOPIC_PAPERS,
}

# Tie-break when two nodes get the same votes and specificity (custom choice): a Task names
# what papers study, which is closest to "papers about X" questions.
LABEL_PRIORITY = {"Task": 0, "Method": 1, "Topic": 2, "Dataset": 3}

# Chunks asked from the vector index; papers have ~3.4 chunks each, so 50 chunks give enough
# distinct papers to keep the top seeds.
CHUNK_CANDIDATES = 50


@dataclass(frozen=True)
class ConceptMatch:
    node_id: str
    label: str
    name: str
    votes: int
    seed_count: int
    node_papers: int

    @property
    def specificity(self) -> float:
        return self.votes / self.node_papers


@dataclass(frozen=True)
class ConceptResult:
    match: ConceptMatch | None
    seed_count: int
    candidates: list[ConceptMatch]


def _raw_cosine(neo4j_similarity: float) -> float:
    """Neo4j returns cosine mapped to [0, 1] as (1 + cos) / 2; convert back to [-1, 1]."""
    return 2.0 * float(neo4j_similarity) - 1.0


def select_seed_papers(
    rows: list[dict[str, Any]], *, min_similarity: float, max_seeds: int
) -> list[str]:
    """Paper ids above the similarity floor, best first, at most max_seeds."""
    ranked = sorted(rows, key=lambda row: (-float(row["similarity"]), str(row["paper_id"])))
    seeds: list[str] = []
    for row in ranked:
        if _raw_cosine(row["similarity"]) < min_similarity:
            break
        seeds.append(str(row["paper_id"]))
        if len(seeds) >= max_seeds:
            break
    return seeds


def choose_concept(
    concept_rows: list[dict[str, Any]],
    seed_count: int,
    *,
    min_votes: int,
    min_specificity: float,
) -> tuple[ConceptMatch | None, list[ConceptMatch]]:
    """Pick the node most seed papers share; return (winner or None, ranked candidates)."""
    candidates: list[ConceptMatch] = []
    for row in concept_rows:
        label = str(row["label"])
        if label not in CONCEPT_INTENTS:
            continue
        votes = len(row["seed_paper_ids"])
        node_papers = max(int(row["node_papers"]), votes)
        candidates.append(
            ConceptMatch(
                node_id=str(row["node_id"]),
                label=label,
                name=str(row["name"]),
                votes=votes,
                seed_count=seed_count,
                node_papers=node_papers,
            )
        )
    candidates.sort(
        key=lambda match: (
            -match.votes,
            -match.specificity,
            LABEL_PRIORITY[match.label],
            match.node_id,
        )
    )

    for match in candidates:
        if match.votes < min_votes:
            # Sorted by votes: nothing after this one can pass either.
            break
        if match.specificity < min_specificity:
            continue
        return match, candidates
    return None, candidates


class ConceptLinker:
    def __init__(
        self,
        repository: Any,
        embedder: EmbeddingProvider,
        *,
        min_similarity: float,
        seed_papers: int,
        min_votes: int,
        min_specificity: float,
    ) -> None:
        self.repository = repository
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.seed_papers = seed_papers
        self.min_votes = min_votes
        self.min_specificity = min_specificity

    async def find(self, question: str) -> ConceptResult:
        query_vector = await self.embedder.embed(question)
        paper_rows = await self.repository.seed_papers(query_vector, CHUNK_CANDIDATES)
        seeds = select_seed_papers(
            paper_rows, min_similarity=self.min_similarity, max_seeds=self.seed_papers
        )
        if len(seeds) < self.min_votes:
            return ConceptResult(match=None, seed_count=len(seeds), candidates=[])

        concept_rows = await self.repository.paper_concepts(seeds)
        match, candidates = choose_concept(
            concept_rows,
            len(seeds),
            min_votes=self.min_votes,
            min_specificity=self.min_specificity,
        )
        return ConceptResult(match=match, seed_count=len(seeds), candidates=candidates)


def concept_note(match: ConceptMatch) -> str:
    """Disclosure shown above the graph answer: how the node was chosen."""
    return (
        f"Graph không có tên khớp trực tiếp với câu hỏi. Em tìm các bài có tóm tắt gần nhất với "
        f"câu hỏi: {match.votes}/{match.seed_count} bài trong số đó thuộc {match.label} "
        f"“{match.name}” trong graph, nên em trả lời theo node này ({match.node_papers} bài)."
    )
