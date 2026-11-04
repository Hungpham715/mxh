# Offline pipeline architecture

Pipeline dựng đồ thị tri thức nghiên cứu NLP/LLM từ nguồn học thuật mở, nhập lên Neo4j AuraDB theo scope, rồi phân tích mạng và đánh giá chất lượng. Mọi bước chạy lại được từ cache; mã nguồn chỉ đọc/ghi trong phạm vi `offline/`.

## Luồng dữ liệu

```text
ACL Anthology XML + arXiv Atom API
  -> fetch (cache theo nguồn, resumable)
  -> OpenAlex /works/doi:<DOI> (bổ sung metadata, định danh W/A/I)
  -> prepare: chuẩn hóa ID, khử trùng, gán định danh tác giả, phân loại chủ đề bằng luật
  -> data/processed/*.jsonl (8 tệp) + manifest.json (SHA-256)
  -> validate: schema, khóa, khóa ngoại, checksum
  -> derive: 10 loại cạnh từ snapshot (src/graph/derive.py)
  -> import: MERGE theo ID ổn định, scope_id trên mọi node/cạnh
  -> analyze: PageRank, Louvain, k-core, small-world (src/analysis/)
```

## Module

| Thư mục | Trách nhiệm |
|---|---|
| `src/data/` | Fetch, chuẩn hóa, hợp đồng JSONL, chủ đề, affiliation |
| `src/graph/` | Suy diễn cạnh, loader Neo4j, kiểm toàn vẹn |
| `src/enrichment/` | Trích xuất Method/Dataset/Task bằng Qwen3.5-4B (kèm bằng chứng), audit, merge, semantic eval |
| `src/evaluation/` | Lấy mẫu phân tầng, đối chiếu nguồn, chấm điểm NER/RE |
| `src/vectors/` | Chunk abstract, embedding bge-m3 (Ollama), import vector/full-text index |
| `src/analysis/` | SNA: mạng đồng tác giả, PageRank, cộng đồng, k-core, small-world |
| `src/cli.py` | Cổng lệnh duy nhất; exit code phân biệt lỗi snapshot/ownership/count/idempotency |

## Nguyên tắc an toàn đám mây

- Chỉ `MERGE` trên ID ổn định; mọi node/cạnh mang `scope_id`.
- Importer từ chối ghi nếu ID của pipeline tồn tại dưới scope khác (không ghi đè dữ liệu người khác).
- Không có DELETE/DROP trong mã; batch 300 có retry; dry-run xuất plan trước khi ghi.
- Scope base (`nlpgraph-v1`), enrichment (`nlpgraph-enrich-empirio4b-20261209`) và vector (`nlpgraph-vec-v1`) tách biệt; chatbot đọc cả ba qua truy vấn tham số hóa.

## Hợp đồng dữ liệu

`schema_version 1`: papers, authors, institutions, venues, paper_authors, affiliations, citations, paper_topics (JSONL) + manifest SHA-256. Chi tiết: `docs/schema.md`; nguồn và tiêu chí chọn mẫu: `docs/sources.md`, `configs/scope.yaml`.