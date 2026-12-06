"""Planned question specs (Spec) and the entity sampling that fills them.

A Spec is one planned question: the query action, its query params, and the gold parse
fields. `_legacy_specs` builds the canonical deterministic templates; `_sampled_specs`
expands every template across many entities for the large sampling mode.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from datasets.generate_from_graph.templates import DEFAULT_FILTERS
from datasets.schema import EntityMention
from graphrag.models import QueryAction


class Spec:
    """One planned question: the action, its query params, and the gold parse fields."""

    def __init__(
        self,
        action: QueryAction,
        params: dict[str, Any],
        values: dict[str, str],
        mentions: list[EntityMention],
        filters: dict[str, Any] | None = None,
    ) -> None:
        self.action = action
        self.params = params
        self.values = values
        self.mentions = mentions
        self.filters = filters if filters is not None else dict(DEFAULT_FILTERS)


def _author_mention(author) -> EntityMention:
    return EntityMention(text=author.name, type="Author")


def _legacy_specs(authors, papers, topics, institutions, methods, datasets, tasks) -> list[Spec]:
    """Canonical templates over the first entities (deterministic plumbing)."""
    if len(authors) < 2 or not all((papers, topics, institutions, methods, datasets, tasks)):
        raise ValueError("graph needs 2 authors and one paper/topic/institution/method/dataset/task")
    author_a, author_b = authors[0], authors[1]
    paper = papers[0]
    topic = topics[0]
    institution = institutions[0]
    method = methods[0]
    dataset = datasets[0]
    task = tasks[0]
    a = {"a": author_a.name}
    ab = {"a": author_a.name, "b": author_b.name}
    p = {"p": paper.name}
    t = {"t": topic.name}
    i = {"i": institution.name}
    m = {"m": method.name}
    d = {"d": dataset.name}
    k = {"k": task.name}
    mention_a = [_author_mention(author_a)]
    mention_ab = [_author_mention(author_a), _author_mention(author_b)]
    mention_paper = [EntityMention(text=paper.name, type="Paper")]
    mention_topic = [EntityMention(text=topic.name, type="Topic")]
    mention_inst = [EntityMention(text=institution.name, type="Institution")]
    mention_method = [EntityMention(text=method.name, type="Method")]
    mention_dataset = [EntityMention(text=dataset.name, type="Dataset")]
    mention_task = [EntityMention(text=task.name, type="Task")]
    author_params = {"author_id": author_a.id}
    pair_params = {"author_id": author_a.id, "other_author_id": author_b.id}
    return [
        Spec(QueryAction.AUTHOR_PAPERS, {**author_params, "year_from": None, "year_to": None}, a, mention_a),
        Spec(QueryAction.COAUTHORS, dict(author_params), a, mention_a),
        Spec(QueryAction.SHARED_PAPERS, dict(pair_params), ab, mention_ab),
        Spec(QueryAction.AUTHOR_AFFILIATIONS, dict(author_params), a, mention_a),
        Spec(QueryAction.COAUTHOR_AFFILIATIONS, dict(author_params), a, mention_a),
        Spec(QueryAction.PAPER_AUTHORS, {"paper_id": paper.id}, p, mention_paper),
        Spec(QueryAction.PAPER_SUMMARY, {"paper_id": paper.id}, p, mention_paper),
        Spec(
            QueryAction.TOPIC_PAPERS,
            {"topic_id": topic.id, "year_from": None, "year_to": None},
            t,
            mention_topic,
        ),
        Spec(QueryAction.PAPER_VENUE, {"paper_id": paper.id}, p, mention_paper),
        Spec(QueryAction.PAPER_CITATIONS, {"paper_id": paper.id, "direction": "both"}, p, mention_paper),
        Spec(QueryAction.ORG_COLLABORATIONS, {"institution_id": institution.id}, i, mention_inst),
        Spec(QueryAction.AUTHOR_PATH, dict(pair_params), ab, mention_ab),
        Spec(QueryAction.NETWORK_TOP, {}, {}, []),
        Spec(QueryAction.PAPER_METHODS, {"paper_id": paper.id}, p, mention_paper),
        Spec(
            QueryAction.METHOD_PAPERS,
            {"method_id": method.id, "year_from": None, "year_to": None},
            m,
            mention_method,
        ),
        Spec(QueryAction.PAPER_DATASETS, {"paper_id": paper.id}, p, mention_paper),
        Spec(
            QueryAction.DATASET_PAPERS,
            {"dataset_id": dataset.id, "year_from": None, "year_to": None},
            d,
            mention_dataset,
        ),
        Spec(QueryAction.PAPER_TASKS, {"paper_id": paper.id}, p, mention_paper),
        Spec(
            QueryAction.TASK_PAPERS,
            {"task_id": task.id, "year_from": None, "year_to": None},
            k,
            mention_task,
        ),
        Spec(QueryAction.METHOD_TRENDS, {"year_from": None, "year_to": None}, {}, []),
    ]


def _pick(items: list, count: int, rng: random.Random) -> list:
    """Return up to `count` distinct items in a reproducible shuffled order."""
    if count <= 0 or not items:
        return []
    shuffled = list(items)
    rng.shuffle(shuffled)
    return shuffled[:count]


def _unique_name_entities(items: list) -> list:
    """Keep only entities whose normalized display name maps to one graph ID.

    Generated questions mention display names, not hidden IDs. A duplicated name would therefore
    produce an ambiguous runtime question while the generated label silently chose one ID.
    Excluding those entities keeps the candidate contract honest; ambiguity cases are generated
    separately and carry an explicit ``ambiguous`` expected status.
    """
    name_counts = Counter(item.name.casefold().strip() for item in items)
    return [item for item in items if name_counts[item.name.casefold().strip()] == 1]


def _sampled_specs(
    authors, papers, topics, institutions, methods, datasets, tasks, per_action: int, rng: random.Random
) -> list[Spec]:
    """Expand every template across many entities to build a large, diverse candidate set."""
    specs: list[Spec] = []

    for author in _pick(authors, per_action, rng):
        mention = [_author_mention(author)]
        values = {"a": author.name}
        specs.append(
            Spec(
                QueryAction.AUTHOR_PAPERS,
                {"author_id": author.id, "year_from": None, "year_to": None},
                values,
                mention,
            )
        )
        specs.append(Spec(QueryAction.COAUTHORS, {"author_id": author.id}, values, mention))
        specs.append(Spec(QueryAction.AUTHOR_AFFILIATIONS, {"author_id": author.id}, values, mention))
        specs.append(Spec(QueryAction.COAUTHOR_AFFILIATIONS, {"author_id": author.id}, values, mention))

    for paper in _pick(papers, per_action, rng):
        mention = [EntityMention(text=paper.name, type="Paper")]
        values = {"p": paper.name}
        specs.append(Spec(QueryAction.PAPER_AUTHORS, {"paper_id": paper.id}, values, mention))
        specs.append(Spec(QueryAction.PAPER_SUMMARY, {"paper_id": paper.id}, values, mention))
        specs.append(Spec(QueryAction.PAPER_VENUE, {"paper_id": paper.id}, values, mention))
        specs.append(
            Spec(QueryAction.PAPER_CITATIONS, {"paper_id": paper.id, "direction": "both"}, values, mention)
        )
        specs.append(Spec(QueryAction.PAPER_METHODS, {"paper_id": paper.id}, values, mention))
        specs.append(Spec(QueryAction.PAPER_DATASETS, {"paper_id": paper.id}, values, mention))
        specs.append(Spec(QueryAction.PAPER_TASKS, {"paper_id": paper.id}, values, mention))

    for topic in _pick(topics, per_action, rng):
        specs.append(
            Spec(
                QueryAction.TOPIC_PAPERS,
                {"topic_id": topic.id, "year_from": None, "year_to": None},
                {"t": topic.name},
                [EntityMention(text=topic.name, type="Topic")],
            )
        )

    for institution in _pick(institutions, per_action, rng):
        specs.append(
            Spec(
                QueryAction.ORG_COLLABORATIONS,
                {"institution_id": institution.id},
                {"i": institution.name},
                [EntityMention(text=institution.name, type="Institution")],
            )
        )

    for method in _pick(methods, per_action, rng):
        specs.append(
            Spec(
                QueryAction.METHOD_PAPERS,
                {"method_id": method.id, "year_from": None, "year_to": None},
                {"m": method.name},
                [EntityMention(text=method.name, type="Method")],
            )
        )

    for dataset in _pick(datasets, per_action, rng):
        specs.append(
            Spec(
                QueryAction.DATASET_PAPERS,
                {"dataset_id": dataset.id, "year_from": None, "year_to": None},
                {"d": dataset.name},
                [EntityMention(text=dataset.name, type="Dataset")],
            )
        )

    for task in _pick(tasks, per_action, rng):
        specs.append(
            Spec(
                QueryAction.TASK_PAPERS,
                {"task_id": task.id, "year_from": None, "year_to": None},
                {"k": task.name},
                [EntityMention(text=task.name, type="Task")],
            )
        )

    # Author pairs for the two-author templates.
    pair_pool = _pick(authors, per_action * 2, rng)
    for index in range(0, len(pair_pool) - 1, 2):
        author_a, author_b = pair_pool[index], pair_pool[index + 1]
        mentions = [_author_mention(author_a), _author_mention(author_b)]
        values = {"a": author_a.name, "b": author_b.name}
        params = {"author_id": author_a.id, "other_author_id": author_b.id}
        specs.append(Spec(QueryAction.SHARED_PAPERS, params, values, mentions))
        specs.append(Spec(QueryAction.AUTHOR_PATH, dict(params), values, mentions))

    # A single network-wide ranking question (no entity to link).
    specs.append(Spec(QueryAction.NETWORK_TOP, {}, {}, []))
    specs.append(Spec(QueryAction.METHOD_TRENDS, {"year_from": None, "year_to": None}, {}, []))

    rng.shuffle(specs)
    return specs
