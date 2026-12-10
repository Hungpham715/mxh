# Phân tích mạng xã hội

## Thế giới nhỏ trên đồ thị tri thức

Đồ thị tri thức dị thể (7.134 nút, 30.970 cạnh đơn sau khi quy về đồ thị đơn vô hướng) là một mạng liên thông. Khoảng cách ngắn nhất trung bình toàn mạng ước lượng bằng BFS từ 400 nguồn ngẫu nhiên (có seed): **L ≈ 4,448** — mọi nút cách nhau trung bình chưa đến 5 cạnh. Hệ số gom cụm C = 0,7373.

So với 30 đồ thị ngẫu nhiên bảo toàn bậc (double-edge swap): C_rand = 0,0066, L_rand = 3,8256. Chỉ số **sigma = 95,38** (C_obs/C_rand chia L_obs/L_rand) thỏa điều kiện thế giới nhỏ: gom cụm cao vượt trội trong khi khoảng cách ngắn tương đương đồ thị ngẫu nhiên. Nguồn: `chatbot/data/atlas/knowledge_graph_small_world.json`.

## Mạng đồng tác giả

Mạng tác giả gồm 5.430 tác giả và 16.754 cạnh đồng tác giả (bậc trung bình 6,17; mật độ 0,0011).

- **PageRank** (xếp hạng node): top 5 là Maosong Sun, Xipeng Qiu, Furu Wei, Ji-Rong Wen, Xuanjing Huang.
- **Louvain** (phát hiện cộng đồng): 624 cộng đồng trên 5.229 tác giả có cạnh, modularity 0,9843 — các nhóm hợp tác tách biệt rất rõ.
- **k-core** (tìm hạt nhân): hạt nhân lớn nhất là 19-core gồm 20 tác giả với 190 cạnh, mật độ 1,0 (một clique hợp tác chặt, trong đó có Philip S. Yu).
- **Đường đi ngắn nhất**: Xipeng Qiu → Furu Wei có độ dài 5 cạnh, mỗi bước kèm bài báo đồng tác giả làm bằng chứng.

Nguồn: `chatbot/data/atlas/author_network.json`; ảnh phân bố bậc và ego-network của top PageRank sinh cục bộ trong `offline/output/analysis/`. Atlas của chatbot hiển thị trực tiếp các kết quả này.