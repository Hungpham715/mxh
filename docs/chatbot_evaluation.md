# Đánh giá chatbot — benchmark 600 câu local/global

## Bộ đề và nguồn đáp án tham chiếu

- `chatbot/evaluation/benchmarks/local_global_600.jsonl` — 600 câu: 200 local (hỏi về một thực thể),
  200 multi-hop (bridge/intersection theo kiểu HotPotQA) và 200 global (tổng hợp toàn corpus, theo năm,
  theo mảng nghiên cứu).
- Câu hỏi sinh theo mẫu từ graph thật với seed cố định. Mọi đáp án tham chiếu ("gold") lấy từ một
  truy vấn Cypher read-only trực tiếp trên cùng scope `nlpgraph-v1` và scope enrichment — không lấy
  từ câu trả lời của chatbot, không dùng nhãn do LLM sinh làm gold.
- Bộ held-out 56 câu (`local_global_heldout_56.jsonl`) diễn đạt theo cách nói tự nhiên, viết trước
  khi chạy, dùng để đo khả năng khái quát ngoài mẫu.

## Hợp đồng chấm điểm (full-match)

Mỗi câu chỉ được tính pass khi:

1. Status đúng kỳ vọng (`answered`/`partial`);
2. Mọi giá trị gold hiện diện trong câu trả lời;
3. Không có giá trị thừa trong `answer_values`.

Câu global yêu cầu thêm: đi qua route `graph_global`, mục được hỏi dẫn đầu câu trả lời, và các số
liệu đếm khớp đúng nguồn. Câu so sánh (năm/số bài) phải nêu tên, năm và cả hai số đếm. Câu
"có viết chung không" với đáp án rỗng phải trả lời "không" rõ ràng thay vì liệt kê sai.

Metric công bố: `accuracy_all`, `accuracy_local` (gồm local + multi-hop), `accuracy_global`,
`precision`, `recall`, `f1` — tính trên các câu đo được, không trộn mức nhãn.

## Kết quả các lượt chạy

Ba lượt chạy thật, cùng hợp đồng chấm full-match ở trên, model Qwen3.5-4B (EmpirioLabs) trên
Neo4j Aura. Lần B đo trước đợt sửa routing, lần D đo sau đợt sửa; bộ held-out 56 câu diễn đạt
tự nhiên viết trước khi chạy. Bộ 600 câu sinh theo mẫu từ graph nên đo độ ổn định của routing
trên các dạng câu đã hỗ trợ; bộ held-out đo khả năng khái quát ngoài mẫu.

| Nhóm câu | Lần B (trước sửa routing) | Lần D (sau sửa routing) | Held-out 56 câu |
|---|---|---|---|
| Local (hỏi về 1 thực thể) | 192/200 (96%) | 198/200 (99%) | 18/20 (90%) |
| Multihop (nối 2–3 bước) | 151/200 (76%) | 199/200 (99,5%) | 18/26 (69%) |
| Global (tổng hợp cả kho) | 87/200 (44%) | 200/200 (100%) | 2/10 (20%) |
| **Tổng** | **430/600 (72%)** | **597/600 (99,5%)** | **38/56 (68%)** |

Sáu metric công bố của từng lượt (accuracy theo nhóm, precision/recall/F1 trung bình trên các
câu đo được giá trị):

| Metric | Lần B | Lần D | Held-out |
|---|---:|---:|---:|
| accuracy_all | 0.717 | 0.995 | 0.679 |
| accuracy_local | 0.858 | 0.993 | 0.783 |
| accuracy_global | 0.435 | 1.000 | 0.200 |
| precision | 0.950 | 1.000 | 0.827 |
| recall | 0.955 | 0.998 | 0.938 |
| f1 | 0.952 | 0.999 | 0.879 |

Các lượt chạy này đo trên snapshot routing phát triển ngày 10/12/2026 mà main hiện mang sau
bản port; workpapers từng lượt (đáp án thô, scored, metrics) nằm cục bộ trong
`chatbot/reports/eval/`. Chạy lại bằng runner ở mục dưới để sinh số liệu của bản hiện tại.

## Chạy benchmark

Cần API thật đang chạy (Neo4j Aura + profile LLM cấu hình trong `chatbot/.env`):

```bash
cd chatbot
uv run uvicorn graphrag.api:app --port 8000
uv run python -m evaluation.run_benchmark600
uv run python -m evaluation.run_benchmark600 \
    --questions benchmarks/local_global_heldout_56.jsonl \
    --output-dir reports/eval/heldout_56
```

Runner ghi từng đáp án ngay khi nhận (dừng giữa chừng vẫn resume được), chấm full-match và xuất
`metrics.json` + `scored.jsonl` trong `reports/eval/` (workpapers cục bộ). `--rescore` chấm lại
các đáp án đã lưu mà không gọi API.

## Kiểm thử tự động đi kèm

- `chatbot/tests/test_benchmark_scoring.py` — hợp đồng chấm điểm của từng dạng câu.
- `chatbot/evaluation/run_eval.py` — chấm theo label level (silver/source-reviewed), in banner
  phân biệt mức nhãn trên mọi báo cáo.
- Fake smoke (`bash scripts/eval_synthetic.sh`) chạy không cần dịch vụ ngoài.

Cấu hình và kết quả chi tiết của từng lượt chạy nằm trong `chatbot/reports/eval/` (cục bộ);
tài liệu này mô tả bộ đề và cách chấm để bất kỳ ai cũng chạy lại được từ bản clone.