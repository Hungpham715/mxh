# Thu thập dữ liệu và xây đồ thị

Nguồn: ACL Anthology XML, arXiv cs.CL Atom API và OpenAlex DOI lookup. Cấu hình chọn mẫu nằm ở `offline/configs/scope.yaml`; quy tắc và ngày truy cập có trong `offline/docs/sources.md`.

| Bước | Kết quả của snapshot |
|---|---:|
| Bài ACL được chọn | 840 |
| Bài arXiv được chọn | 252 |
| Bản ghi OpenAlex khớp | 1.090/1.092 |
| Preprint arXiv gộp vào ACL | 1 |
| Bài còn lại | 1.091 |

DOI và OpenAlex work ID giúp gộp bản ghi bài báo. Author ID và institution ID thuộc nguồn định danh riêng; khi thiếu định danh đủ tin cậy, pipeline giữ ID theo nguồn, không hợp nhất người chỉ vì trùng tên. JSONL sau chuẩn hóa và SHA-256 manifest nằm ở `offline/data/processed/`; cấu trúc tại `offline/docs/schema.md`.

Đồ thị base `nlpgraph-v1`: 7.134 nút (1.091 Paper, 5.430 Author, 600 Institution, 7 Venue, 6 Topic), 30.971 quan hệ thuộc 10 loại. Mỗi quan hệ lưu scope và giấy tờ nguồn. Nguồn đếm: `offline/output/analysis/graph_counts.json` và `offline/data/processed/manifest.json`.

Qwen3.5-4B chạy lại phần làm giàu trên 1.091 abstract đã thu thập. Lượt này không crawl lại ACL, arXiv hay OpenAlex. Scope enrichment riêng chứa 4.958 nút Method/Dataset/Task và 7.235 quan hệ; nguồn đếm: `offline/output/neo4j/import_enrichment_report_nlpgraph_enrich_empirio4b_20261209_latest.json`.
