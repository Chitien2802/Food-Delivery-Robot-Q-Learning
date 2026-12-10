# Full state và local state

Giữ cùng bản đồ, chuyển động, reward, bốn hành động, Q khởi tạo và tham số học. Chỉ đổi mã hóa state.

| Encoding | Seed | Thành công | Baseline | Va chạm động | Bước khi thành công | State chưa học | Số state Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 42 | 58.6% | 58.8% | 41.4% | 26.00 | 99.54% | 569,628 |
| full | 43 | 58.8% | 58.8% | 41.2% | 26.00 | 99.64% | 565,242 |
| full | 44 | 58.6% | 58.8% | 41.4% | 26.00 | 99.51% | 567,996 |
| local | 42 | 80.0% | 58.8% | 19.8% | 34.79 | 0.08% | 2,048 |
| local | 43 | 74.0% | 58.8% | 21.8% | 48.00 | 0.04% | 2,057 |
| local | 44 | 78.8% | 58.8% | 21.2% | 33.81 | 0.06% | 2,073 |

aggregate.json ghi mean và độ lệch chuẩn qua seed huấn luyện; các model dùng chung tập seed đánh giá, không coi là các mẫu độc lập hoàn toàn.

Local key = (agent_x, agent_y, mask8). Bit: NW,N,NE,W,E,SW,S,SE. Không chứa robot ở xa hoặc ID robot. Môi trường vẫn mô phỏng đầy đủ robot. Đây là quan sát rút gọn: các trạng thái đầy đủ khác nhau có thể cùng key, nên không bảo đảm tính Markov hay hội tụ Q-Learning chính xác. Tỷ lệ state chưa học thấp không tự bảo đảm an toàn.

Các đường train còn phản ánh epsilon decay. Kết luận dựa trên đánh giá epsilon=0. Số bước báo cáo chỉ tính các lượt thành công; phải xem cùng collision và timeout, tránh bỏ qua thất bại.
