"""Question templates and default filters shared by the graph dataset generator.

QUESTION_TEMPLATES holds the canonical single surface form per query action (legacy mode),
QUESTION_VARIANTS holds the two independently worded forms used by sampling mode, and
DEFAULT_FILTERS mirrors graphrag.models.QueryFilters for every generated case.
"""

from __future__ import annotations

from typing import Any

from graphrag.models import QueryAction

QUESTION_TEMPLATES = {
    QueryAction.AUTHOR_PAPERS: "{a} có những bài báo nào trong corpus?",
    QueryAction.COAUTHORS: "Đồng tác giả của {a} là ai?",
    QueryAction.SHARED_PAPERS: "{a} và {b} có bài báo chung nào?",
    QueryAction.AUTHOR_AFFILIATIONS: "{a} gắn với tổ chức nào theo từng bài báo?",
    QueryAction.COAUTHOR_AFFILIATIONS: "Tổ chức của đồng tác giả {a} trên bài chung là gì?",
    QueryAction.PAPER_AUTHORS: "Ai là tác giả của {p}?",
    QueryAction.PAPER_SUMMARY: "Bài {p} nói về nội dung gì?",
    QueryAction.TOPIC_PAPERS: "Các bài đã gắn nhãn chủ đề {t} là gì?",
    QueryAction.PAPER_VENUE: "Bài {p} xuất hiện ở venue nào?",
    QueryAction.PAPER_CITATIONS: "Bài {p} được trích dẫn bởi bài nào trong corpus?",
    QueryAction.ORG_COLLABORATIONS: "{i} hợp tác với tổ chức nào trong corpus?",
    QueryAction.AUTHOR_PATH: "Đường đồng tác giả giữa {a} và {b} là gì?",
    QueryAction.NETWORK_TOP: "Top tác giả theo số đồng tác giả riêng biệt là ai?",
    QueryAction.PAPER_METHODS: "Bài {p} sử dụng phương pháp nào?",
    QueryAction.METHOD_PAPERS: "Những bài nào sử dụng phương pháp {m}?",
    QueryAction.PAPER_DATASETS: "Bài {p} được đánh giá trên bộ dữ liệu nào?",
    QueryAction.DATASET_PAPERS: "Những bài nào được đánh giá trên {d}?",
    QueryAction.PAPER_TASKS: "Bài {p} giải quyết bài toán nào?",
    QueryAction.TASK_PAPERS: "Những bài nào giải quyết bài toán {k}?",
    QueryAction.METHOD_TRENDS: "Phương pháp nào được dùng nhiều nhất trong corpus?",
}

# Two independently worded surface forms per graph action. Sampling applies both forms across
# hundreds of distinct entities; this adds linguistic diversity without multiplying database
# queries or cloning a handful of facts thousands of times.
QUESTION_VARIANTS = {
    QueryAction.AUTHOR_PAPERS: (
        "{a} có những bài báo nào trong corpus?",
        "Hãy liệt kê các công trình của {a} trong tập dữ liệu.",
    ),
    QueryAction.COAUTHORS: (
        "Đồng tác giả của {a} là ai?",
        "Trong corpus, {a} đã viết bài cùng những ai?",
    ),
    QueryAction.SHARED_PAPERS: (
        "{a} và {b} có bài báo chung nào?",
        "Công trình nào trong corpus có cả {a} và {b}?",
    ),
    QueryAction.AUTHOR_AFFILIATIONS: (
        "{a} gắn với tổ chức nào theo từng bài báo?",
        "Theo bằng chứng trên bài, {a} khai báo các cơ quan nào?",
    ),
    QueryAction.COAUTHOR_AFFILIATIONS: (
        "Tổ chức của đồng tác giả {a} trên bài chung là gì?",
        "Các đồng tác giả của {a} thuộc cơ quan nào trên đúng bài viết chung?",
    ),
    QueryAction.PAPER_AUTHORS: (
        "Ai là tác giả của {p}?",
        "Bài {p} có danh sách tác giả nào?",
    ),
    QueryAction.PAPER_SUMMARY: (
        "Bài {p} nói về nội dung gì?",
        "Tóm tắt công trình {p} theo abstract.",
    ),
    QueryAction.TOPIC_PAPERS: (
        "Các bài đã gắn nhãn chủ đề {t} là gì?",
        "Corpus có những công trình nào thuộc chủ đề {t}?",
    ),
    QueryAction.PAPER_VENUE: (
        "Bài {p} xuất hiện ở venue nào?",
        "Venue của công trình {p} là gì?",
    ),
    QueryAction.PAPER_CITATIONS: (
        "Bài {p} được trích dẫn bởi bài nào trong corpus?",
        "Những citation nội bộ corpus liên quan đến {p} là gì?",
    ),
    QueryAction.ORG_COLLABORATIONS: (
        "{i} hợp tác với tổ chức nào trong corpus?",
        "Các cơ quan đồng xuất hiện trên bài với {i} gồm những nơi nào?",
    ),
    QueryAction.AUTHOR_PATH: (
        "Đường đồng tác giả giữa {a} và {b} là gì?",
        "Hãy tìm đường nối {a} với {b} qua tối đa bốn cạnh đồng tác giả.",
    ),
    QueryAction.NETWORK_TOP: (
        "Top tác giả theo số đồng tác giả riêng biệt là ai?",
        "Xếp hạng tác giả có nhiều cộng tác viên khác nhau nhất trong graph.",
    ),
    QueryAction.PAPER_METHODS: (
        "Bài {p} sử dụng phương pháp nào?",
        "Các Method được trích xuất từ abstract của {p} là gì?",
    ),
    QueryAction.METHOD_PAPERS: (
        "Những bài nào sử dụng phương pháp {m}?",
        "Corpus có công trình nào nhắc việc dùng {m}?",
    ),
    QueryAction.PAPER_DATASETS: (
        "Bài {p} được đánh giá trên bộ dữ liệu nào?",
        "Các Dataset được trích xuất từ abstract của {p} là gì?",
    ),
    QueryAction.DATASET_PAPERS: (
        "Những bài nào được đánh giá trên {d}?",
        "Corpus có công trình nào báo cáo kết quả trên {d}?",
    ),
    QueryAction.PAPER_TASKS: (
        "Bài {p} giải quyết bài toán nào?",
        "Các Task được trích xuất từ abstract của {p} là gì?",
    ),
    QueryAction.TASK_PAPERS: (
        "Những bài nào giải quyết bài toán {k}?",
        "Corpus có công trình nào nhắm tới task {k}?",
    ),
    QueryAction.METHOD_TRENDS: (
        "Phương pháp nào được dùng nhiều nhất trong corpus?",
        "Xếp hạng Method theo số bài báo có bằng chứng trong abstract.",
    ),
}

# Default filters mirror graphrag.models.QueryFilters; citation_direction is the only one a
# template varies today.
DEFAULT_FILTERS: dict[str, Any] = {
    "year_from": None,
    "year_to": None,
    "topic_id": None,
    "citation_direction": "both",
}
