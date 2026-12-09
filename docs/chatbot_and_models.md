# Chatbot GraphRAG và mô hình

`chatbot/` nhận câu hỏi, nhận diện thực thể, chọn truy vấn Cypher đọc từ catalog, nối các cạnh theo schema rồi tạo câu trả lời kèm nguồn bài báo. Với câu hỏi cần nhiều bước, bộ định tuyến đi tối đa **5 cạnh** qua Author, Paper, Institution, Venue, Topic, Method, Dataset, Task (multi-hop dị thể). Atlas trình bày snapshot PageRank, Louvain, k-core và khoảng cách mạng.

## Hai chế độ sinh câu trả lời (model raw, không fine-tuning)

| Cấu hình | Mô hình | Phụ thuộc |
|---|---|---|
| `LOCAL=true` | Qwen3 qua Ollama (mặc định `qwen3:0.6b`, cấu hình được `qwen3:8b`) | Ollama và model cài tại máy |
| `LOCAL=false` | `qwen3-5-4b` trên EmpirioLabs (mặc định của máy này) | API key cá nhân trong `.env` |

Cả hai đều ≤ 9 tỷ tham số theo tên bản mô hình. Nhà cung cấp API và model ID có trong [tài liệu EmpirioLabs](https://docs.empiriolabs.ai/models/qwen3-5-4b). `.env.example` ghi cách chọn profile; thông tin đăng nhập AuraDB và API không nằm trong Git.

## Truy xuất hybrid

Ngoài catalog Cypher, chatbot có nhánh hybrid: embedding `bge-m3` (1.024 chiều) cho 3.676 đoạn abstract của 1.091 bài, kết hợp vector index và full-text index trên Neo4j (`nlpgraph_chunk_embedding`, `nlpgraph_chunk_text`, cả hai ONLINE), xếp hạng lại rồi mở rộng sang các nút khái niệm. Nhánh này chạy khi Ollama phục vụ `bge-m3` tại máy; kết quả vẫn luôn kèm nguồn từ graph.

Kết quả từ Neo4j là căn cứ duy nhất để tạo đáp án; citation do server sinh từ truy vấn, không phải từ chữ của model. Chế độ fake được gắn nhãn mô phỏng. Các gate kiểm thử chạy theo `chatbot/README.md`; số liệu benchmark nhiều bước nằm ở [chatbot_evaluation.md](chatbot_evaluation.md).