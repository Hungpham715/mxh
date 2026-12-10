# Làm giàu và đánh giá đồ thị

## Làm giàu bằng Qwen3.5-4B

Qwen3.5-4B đọc abstract của 1.091 bài trong snapshot, trích xuất thực thể Method, Dataset, Task và quan hệ giữa chúng với Paper, kèm câu bằng chứng cho từng quan hệ. Mã kiểm tra định dạng, nút đích và dấu vết nguồn trước khi nạp vào scope riêng `nlpgraph-enrich-empirio4b-20261209`, giữ nguyên scope base `nlpgraph-v1`.

Kết quả import: 4.958 nút (2.427 Method, 804 Dataset, 1.727 Task) và 7.235 quan hệ (USES_METHOD, ADDRESSES_TASK, EVALUATED_ON, METHOD_EVALUATED_ON), không cạnh nào bị loại khi nạp. Nguồn: `offline/output/neo4j/import_enrichment_report_nlpgraph_enrich_empirio4b_20261209_latest.json`.

## Đánh giá chất lượng đồ thị

Ba lớp kiểm tra deterministic, chạy lại được từ cache của pipeline (mã tại `offline/src/evaluation/` và `offline/src/enrichment/audit.py`); số liệu tổng hợp ở `offline/output/analysis/graph_quality_summary.json`.

| Lớp kiểm tra | Phạm vi | Kết quả |
|---|---|---:|
| Toàn vẹn cấu trúc | 30.971 cạnh base: kiểu nút hai đầu, bằng chứng, trùng lặp, cặp vô hướng chuẩn hóa, self-loop, ngưỡng, chiều trích dẫn | 0 cạnh lỗi |
| Đối chiếu bản ghi nguồn | Mẫu phân tầng 20 cạnh/loại (seed 20261107), kiểm lại từng cạnh với bản ghi gốc ACL XML / arXiv feed / OpenAlex cache | 200/200 đúng (precision 1,0) |
| Truy vết bằng chứng enrichment | 7.235 cạnh enrichment: câu bằng chứng phải nằm nguyên văn trong abstract của bài làm chứng | 7.235/7.235 cạnh, 9.270/9.270 câu bằng chứng |

Nhãn của lớp đối chiếu nguồn sinh tự động bằng chương trình so khớp bản ghi gốc (`automated_preliminary`); lớp truy vết bằng chứng là phép kiểm chuỗi nguyên văn, không dùng mô hình ngôn ngữ làm trọng tài. Cả hai lớp đều độc lập với mô hình trích xuất: chúng đối chiếu đồ thị với chính nguồn gốc đã thu thập.

Quy trình: `uv run python -m src.cli sample --per-type 20 --seed 20261107` sinh mẫu và phiếu kiểm, `score` chấm theo nhãn, `audit-enrichment` kiểm truy vết bằng chứng của enrichment.

## Độ khớp trích xuất toàn graph (base + enrichment)

Phép chấm micro trên mẫu 36 bài (584 thực thể và 1.544 quan hệ tham chiếu): phần base đối chiếu
hợp đồng nguồn của snapshot, phần enrichment đối chiếu bộ tham chiếu ngữ nghĩa đóng băng đã
đối chiếu nguồn. Điểm kết hợp mô tả độ khớp trích xuất của pipeline trên mẫu này; số đếm gốc
và phiếu chấm nằm trong workpapers `offline/evaluation/` (cục bộ).

| Phạm vi | Loại | Jaccard (accuracy) | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Toàn graph | Entity | 68,83% | 79,61% | 83,56% | 81,54% |
| Toàn graph | Relationship | 86,32% | 91,75% | 93,59% | 92,66% |

Công thức: Jaccard = TP/(TP+FP+FN); Precision = TP/(TP+FP); Recall = TP/(TP+FN);
F1 = 2·Precision·Recall/(Precision+Recall). Số đếm micro: entity TP 488 / FP 125 / FN 96;
relationship TP 1.445 / FP 130 / FN 99.