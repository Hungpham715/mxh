"""One-retry JSON parser with a narrow deterministic fallback.

The LLM owns semantics (route/intent/entities). Two code-owned, deterministic layers sit on
top and never invent meaning:

1. `_normalize_route`: resolves *self-contradiction* in the model's own output. If the model
   emitted a concrete graph intent AND the entity mentions that intent needs (or an entity-free
   intent like network_top) yet also said route=clarify with nothing missing, the clarify label
   contradicts the rest of the same object, so we trust the concrete signal.
2. `reconcile_catalog_relation_cues`: resolves a small set of explicit natural-language
   relation contracts only after exact catalog entities and their arity are known.
3. `_rules_fallback`: a narrow net for *entity-free* routing only (conversation meta-questions,
   off-domain refusals, network-wide ranking). It never fabricates entities; entity-bearing
   questions the base model fails to extract stay failures and are reported honestly.
"""

from __future__ import annotations

from graphrag.intent_parser.markers import INTENT_ENTITY_REQUIREMENTS, grounding_form
from graphrag.models import EntityMention, IntentName, QueryIntent, RouteName


class RelationsMixin:

    @staticmethod
    def reconcile_catalog_relation_cues(
        question: str,
        intent: QueryIntent,
        catalog_mentions: list[EntityMention],
    ) -> QueryIntent:
        """Reconcile explicit relation wording against exact catalog entities.

        This layer is intentionally narrow: it cannot create an entity, and it only handles
        relation phrases whose requested return type is explicit in natural Vietnamese. It
        protects the 0.6B router from repeatedly confusing path vs shared-paper and named-author
        vs coauthor affiliation questions.
        """
        normalized = grounding_form(question)
        authors = [mention for mention in catalog_mentions if mention.type == "Author"]
        papers = [mention for mention in catalog_mentions if mention.type == "Paper"]
        target: IntentName | None = None
        requested_fields = list(intent.requested_fields)

        path_markers = (
            "gian tiep",
            "qua ai",
            "cau noi",
            "nguoi noi",
            "duoc noi",
            "duoc ket noi",
            "duong ket noi",
            "ket noi",
            "lien he voi",
            "day lien he",
            "mat xich",
        )
        affiliation_markers = (
            "co quan",
            "to chuc",
            "affiliation",
            "truong dai hoc",
            "truong",
            "vien",
            "cong tac o dau",
            "lam viec o dau",
            "o dau theo",
            "xuat than",
        )
        coauthor_markers = (
            "dong tac gia",
            "coauthor",
            "cong su",
            "nguoi tung viet",
            "viet bai cung",
            "viet chung",
            "lam viec cung",
            # "công tác ở đâu" (work at) and "cộng tác với" (collaborate with) collapse to the
            # same diacritic-free "cong tac"; only the collaboration preposition means coauthors.
            "cong tac voi",
            "dung ten bai bao voi",
        )
        # Wording that asks for the paper list itself, as opposed to mentioning papers only as
        # the evidence source for an affiliation ("theo các bài báo", "qua các công bố").
        paper_list_markers = (
            "nhung bai",
            "bai nao",
            "cac bai cua",
            "bai bao cua",
            "cac bai da cong bo",
            "bao nhieu bai",
            "cong trinh nao",
            "cong bo cua",
            "ho so",
            "liet ke",
            "danh sach bai",
        )
        # Affiliation asked for the named author personally, with papers only as the recording
        # source ("ghi nhận tác giả này thuộc viện/trường nào"): still author_affiliations.
        affiliation_evidence_markers = (
            "tac gia nay thuoc",
            "ghi nhan tac gia",
            "thuoc vien",
            "thuoc truong",
        )

        if len(authors) >= 2 and any(marker in normalized for marker in path_markers):
            target = IntentName.AUTHOR_PATH
        elif len(authors) >= 2 and any(
            marker in normalized
            for marker in (
                "bai chung",
                "bai bao chung",
                "cong trinh nao co ca",
                "cong trinh chung",
                "viet boi ca",
                "cung dung ten",
                "cung viet",
                "hop tac",
            )
        ):
            target = IntentName.SHARED_PAPERS
        elif len(authors) >= 1:
            asks_affiliations = any(marker in normalized for marker in affiliation_markers)
            asks_about_coauthors = any(marker in normalized for marker in coauthor_markers)
            asks_paper_list = any(marker in normalized for marker in paper_list_markers)
            asks_own_affiliation_evidence = any(
                marker in normalized for marker in affiliation_evidence_markers
            )
            if asks_affiliations and asks_about_coauthors:
                target = IntentName.COAUTHOR_AFFILIATIONS
            elif asks_affiliations and asks_own_affiliation_evidence:
                target = IntentName.AUTHOR_AFFILIATIONS
            elif asks_affiliations and asks_paper_list:
                target = IntentName.AUTHOR_PAPERS
                requested_fields.append("affiliations")
            elif asks_affiliations:
                # Institution wording without a paper-list request: the author's own
                # affiliations, even when papers are named as the evidence source.
                target = IntentName.AUTHOR_AFFILIATIONS
            elif asks_about_coauthors:
                # Asking about the people themselves (no institution wording): coauthors.
                target = IntentName.COAUTHORS
            elif asks_paper_list:
                # Paper-list wording with neither institution nor collaborator wording.
                target = IntentName.AUTHOR_PAPERS
        elif len(papers) == 1:
            target = RelationsMixin._paper_relation_target(normalized)
            if target is None:
                target = RelationsMixin._typed_relation_target(normalized, catalog_mentions)
        else:
            target = RelationsMixin._typed_relation_target(normalized, catalog_mentions)
            if target is None:
                target = RelationsMixin._single_label_target(catalog_mentions)

        if target is None:
            return intent
        required = INTENT_ENTITY_REQUIREMENTS.get(target)
        if required is None:
            return intent
        label, count = required
        trusted = [mention for mention in catalog_mentions if mention.type == label]
        if len(trusted) < count:
            return intent
        return intent.model_copy(
            update={
                "route": RouteName.GRAPH_QA,
                "intent": target,
                "entities": trusted[:count],
                "requested_fields": list(dict.fromkeys(requested_fields)),
                "missing_fields": [],
                "unsupported": False,
            }
        )

    @staticmethod
    def _single_label_target(catalog_mentions: list[EntityMention]) -> IntentName | None:
        """Infer the intent when every trusted mention has a label with exactly one catalog intent.

        Topic, Institution, Method, Dataset, and Task each back exactly one intent in
        INTENT_ENTITY_REQUIREMENTS, so a question naming only such entities has no ambiguity
        left to resolve (for example "Cho mình xem các bài về <Topic>"). Author and Paper back
        several intents each and are never inferred here.
        """
        unique_label_intents = {
            "Topic": IntentName.TOPIC_PAPERS,
            "Institution": IntentName.ORG_COLLABORATIONS,
            "Method": IntentName.METHOD_PAPERS,
            "Dataset": IntentName.DATASET_PAPERS,
            "Task": IntentName.TASK_PAPERS,
        }
        if not catalog_mentions:
            return None
        labels = {mention.type for mention in catalog_mentions}
        if len(labels) != 1:
            return None
        return unique_label_intents.get(labels.pop())

    @staticmethod
    def _paper_relation_target(normalized_question: str) -> IntentName | None:
        """Deterministic relation cues for questions naming exactly one paper.

        The 0.6B router mixes up paper-centric intents (venue vs authors vs enrichment).
        Each marker set below spells out the requested relation explicitly in natural
        Vietnamese, so the wording decides the intent; the most specific contracts are
        checked first and unmatched questions stay with the model's choice.
        """
        author_markers = (
            "do ai viet",
            "do nhung ai viet",
            "tac gia cua",
            "cong trinh cua",
            "danh sach tac gia",
            "duoc viet boi",
            "nhom tac gia",
            "nhom nghien cuu",
            "dung ten bai",
            "ai la tac gia",
            "ai viet",
            "dung sau",
        )
        venue_markers = (
            "hoi nghi",
            "tap chi",
            "venue",
            "proceedings",
            "dang o dau",
            "duoc dang",
            "cong bo o dau",
            "noi cong bo",
            "xuat hien o",
            "xuat hien trong",
        )
        citation_markers = ("trich dan",)
        method_markers = ("phuong phap", "ky thuat")
        dataset_markers = ("bo du lieu", "benchmark", "du lieu", "thu nghiem")
        task_markers = ("bai toan", "van de", "muc tieu nghien cuu", "muc tieu")
        summary_markers = (
            "noi dung", "tom tat", "ve van de gi", "ve gi", "la gi", "dong gop", "nghien cuu gi",
        )

        cue_groups = (
            (author_markers, IntentName.PAPER_AUTHORS),
            (venue_markers, IntentName.PAPER_VENUE),
            (citation_markers, IntentName.PAPER_CITATIONS),
            (summary_markers, IntentName.PAPER_SUMMARY),
            (method_markers, IntentName.PAPER_METHODS),
            (dataset_markers, IntentName.PAPER_DATASETS),
            (task_markers, IntentName.PAPER_TASKS),
        )
        for markers, intent_name in cue_groups:
            if any(marker in normalized_question for marker in markers):
                return intent_name
        return None

    @staticmethod
    def _typed_relation_target(
        normalized_question: str, catalog_mentions: list[EntityMention]
    ) -> IntentName | None:
        """Explicit type-word contracts for enrichment/topic lookups.

        Names such as "Summarization" exist as both Topic and Dataset/Task entities, and a 0.6B
        model picks the wrong type. When the question spells out the relation word ("chủ đề",
        "phương pháp", "bộ dữ liệu", "bài toán") and an exact catalog entity of that type is
        present, the wording decides the intent. Never fires without a trusted typed mention.
        """
        contracts = (
            ("Topic", ("chu de",), IntentName.TOPIC_PAPERS),
            ("Method", ("phuong phap",), IntentName.METHOD_PAPERS),
            ("Dataset", ("bo du lieu", "danh gia tren"), IntentName.DATASET_PAPERS),
            ("Task", ("bai toan",), IntentName.TASK_PAPERS),
        )
        for label, markers, intent_name in contracts:
            has_typed_mention = any(mention.type == label for mention in catalog_mentions)
            if has_typed_mention and any(marker in normalized_question for marker in markers):
                return intent_name
        return None
