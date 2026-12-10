"""Multi-hop questions: plan a short path over the graph schema and walk it step by step.

Why this module exists
----------------------
The intent parser maps a question to ONE catalog action, and every catalog action is one graph
step. A question such as "Tác giả của những bài dùng phương pháp Adapter thuộc cơ quan nào?"
needs several steps (Method -> Paper -> Author -> Institution). The LLM next-step loop could in
theory chain actions, but the 0.6B model stops after the first step, and each catalog action
takes a single id. Such questions were answered with first-step facts only.

What it does
------------
1. `detect_multi_hop` (pure code, no LLM): find the anchors (exact catalog names in the
   question), the asked-for node type ("cơ quan nào", "bộ dữ liệu nào", ...) and the other type
   words the question mentions. Then pick the shortest schema path that passes through them.
2. `walk_path`: run one reviewed read-only hop template per step over the whole frontier.
3. `compose_outcome`: build a deterministic answer that shows the path taken and, for every
   result, one evidence trail back to the anchor. Only edges on those trails become facts.

Pattern classification: deterministic, code-owned routing over trusted catalog names is a
project convention here (see `reconcile_catalog_relation_cues` and concept linking). Planning a
path with breadth-first search over a schema graph is a standard technique; the keyword lists
below are a custom choice for this corpus.
"""

from __future__ import annotations

import re

# Rows fetched per step. Hop rows are internal working data (one row per edge), so this is far
# larger than the page of displayed answers: totals ("Có N cơ quan") must be exact even when
# only the first page is listed. The whole graph has ~6,100 authorship and ~4,300 affiliation


# (phrase, kind). Matching runs longest phrase first and blanks every match, so
# "đồng tác giả" wins over "tác giả" and "bài toán" wins over "bài".
TYPE_WORDS: tuple[tuple[str, str], ...] = (
    ("người viết chung", "Coauthor"),
    ("đồng tác giả", "Coauthor"),
    ("viết bài cùng", "Coauthor"),
    ("viết chung", "Coauthor"),
    ("cùng viết", "Coauthor"),
    ("cộng sự", "Coauthor"),
    # "cộng tác với" is people working together. "hợp tác với" is NOT listed: in this corpus it
    # is how institution-to-institution collaboration is asked (the org_collaborations template).
    ("cộng tác với", "Coauthor"),
    ("co-authors", "Coauthor"),
    ("coauthors", "Coauthor"),
    ("coauthor", "Coauthor"),
    ("collaborators", "Coauthor"),
    ("nhà nghiên cứu", "Author"),
    ("người đứng tên", "Author"),
    ("người viết", "Author"),
    ("tác giả", "Author"),
    ("researchers", "Author"),
    ("authors", "Author"),
    ("author", "Author"),
    ("trường đại học", "Institution"),
    ("viện nghiên cứu", "Institution"),
    ("đại học", "Institution"),
    ("viện", "Institution"),
    ("cơ quan", "Institution"),
    ("tổ chức", "Institution"),
    ("đơn vị", "Institution"),
    ("institutions", "Institution"),
    ("institution", "Institution"),
    ("affiliations", "Institution"),
    ("organizations", "Institution"),
    ("phương pháp", "Method"),
    ("kỹ thuật", "Method"),
    ("techniques", "Method"),
    ("methods", "Method"),
    ("method", "Method"),
    ("bộ dữ liệu", "Dataset"),
    ("tập dữ liệu", "Dataset"),
    ("benchmarks", "Dataset"),
    ("benchmark", "Dataset"),
    ("datasets", "Dataset"),
    ("dataset", "Dataset"),
    ("bài toán", "Task"),
    ("nhiệm vụ", "Task"),
    ("tasks", "Task"),
    ("task", "Task"),
    ("chủ đề", "Topic"),
    ("topics", "Topic"),
    ("topic", "Topic"),
    ("hội nghị", "Venue"),
    ("tạp chí", "Venue"),
    ("conferences", "Venue"),
    ("venues", "Venue"),
    ("venue", "Venue"),
    ("bài báo", "Paper"),
    ("công trình", "Paper"),
    ("publications", "Paper"),
    ("papers", "Paper"),
    ("paper", "Paper"),
    ("bài", "Paper"),
)

# The asked-for type is the type word next to a question word:
# - Vietnamese: "<type word> [one optional word] nào/gì" ("cơ quan nào", "bài báo nào khác");
# - a request: "danh sách / liệt kê / kể tên / tìm (giúp mình) / cho mình xem [các|những] <type>"
#   or "which / what / list / show me / give me / find [the|all] <type word>".
VI_ASKED_AFTER = re.compile(r"^\s+(?:\S+\s+)?(?:nào|gì)(?!\w)")
ASKED_BEFORE = re.compile(
    r"(?<!\w)(?:danh sách|liệt kê|kể tên|tìm(?: giúp)?(?: mình| tôi| em)?|cho (?:mình|tôi|em) xem"
    r"|which|what|list|show me|give me|find)"
    r"\s+(?:(?:các|những|tất cả|the|all)\s+)?(?:other\s+)?$"
)
# "đăng ở đâu" / "published where" asks for a venue; any other "ở đâu / từ đâu / where" asks
# where people work, i.e. an institution.
VENUE_WHERE_PATTERN = re.compile(
    r"(?<!\w)(?:đăng|công bố|xuất bản|published|appear(?:ed)?)"
    r"\s+(?:\S+\s+)?(?:ở|tại|in)?\s*(?:đâu|where)(?!\w)"
)
# English puts the verb after the subject: "where was the paper X published?".
VENUE_WHERE_LATER_PATTERN = re.compile(
    r"(?<!\w)where\s+(?:was|were|is|are|has|have)(?!\w).*(?<!\w)(?:published|appeared|presented)(?!\w)"
)
# "tác giả đầu tiên" / "first author" restricts Paper -> Author to the FIRST_AUTHOR_OF edge.
FIRST_AUTHOR_PATTERN = re.compile(r"(?<!\w)(?:tác giả đầu tiên|tác giả chính|first author|lead author)(?!\w)")
INSTITUTION_WHERE_PATTERN = re.compile(r"(?<!\w)(?:ở đâu|từ đâu|where)(?!\w)")
# "ai"/"who" is only trusted in these phrases. A bare "ai" is often the English word "AI",
# and "who" inside a sentence is usually a relative pronoun ("authors who wrote ...").
WHO_PATTERN = re.compile(r"(?<!\w)(?:là ai|ai là|ai đã|ai viết|ai từng|những ai)(?!\w)|^\s*who(?!\w)")

ANCHOR_PLACEHOLDER = "§"

# "trong tập dữ liệu" / "in the dataset" with no dataset name after it means "in this corpus"
# (observed 435 times in the held-out eval set), not the Dataset node type.
CORPUS_PHRASE = re.compile(
    r"(?<!\w)(?:trong|in)\s+(?:the\s+)?(?:tập dữ liệu|bộ dữ liệu|dữ liệu|corpus|dataset)(?!\s*§)"
)

# Types a question routes THROUGH ("đồng tác giả của X", "bài dùng phương pháp nào").
# Paper/Author words are usually context ("theo các bài báo", "tác giả X") and Institution only
# links back to authors, so mentioning them does not force a longer path.
DETOUR_KINDS = {"Coauthor", "Method", "Dataset", "Task", "Topic", "Venue"}

LABEL_NOUNS = {
    "Author": "tác giả",
    "Coauthor": "đồng tác giả",
    "Paper": "bài báo",
    "Institution": "cơ quan",
    "Method": "phương pháp",
    "Dataset": "bộ dữ liệu",
    "Task": "bài toán",
    "Topic": "chủ đề",
    "Venue": "venue",
}
TEXT_MINED_LABELS = {"Method", "Dataset", "Task"}
# Anchor types whose names come from automatic extraction (and may be ordinary words).
TEXT_MINED_KINDS = {"Method", "Dataset", "Task", "Topic"}
