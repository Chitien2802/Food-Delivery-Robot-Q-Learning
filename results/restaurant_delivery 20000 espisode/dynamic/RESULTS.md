# Kết quả bước môi trường động

Đã train thực tế hai model riêng, mỗi model 20.000 episode, seed 42.
Khởi tạo từ Q-table tĩnh trong `output/my_first_training/q_table.npz`;
sau đó học tiếp bằng reward của môi trường động. Không khởi tạo bằng BFS.

Đánh giá 200 episode với epsilon=0, không cập nhật Q-table; environment seed
1.000.042 đến 1.000.241, khác các seed train. Các robot khởi đầu ngẫu nhiên
và di chuyển ngẫu nhiên ở mỗi bước. Baseline sử dụng nguyên policy tĩnh trên
cùng tập seed, không học phản ứng với vị trí robot động.

| Robot động | Baseline thành công | Sau train | Va chạm động sau train | Số bước trung bình khi thành công |
|---|---:|---:|---:|---:|
| 1 | 83% | 99,5% (199/200) | 0,5% | 29,34 |
| 2 | 69% | 71,5% (143/200) | 28,5% | 26,15 |

Không có timeout trong hai tập đánh giá. Model một robot có 15 lần va chạm
tĩnh trong tổng 200 episode; model hai robot không có va chạm tĩnh.

Q-table lưu 25.158 state với một robot và 476.819 state với hai robot.
Tỷ lệ bước đánh giá gặp state chưa được cập nhật: 0% với một robot và 48,32%
với hai robot. Với state chưa gặp, model quay về giá trị khởi tạo tĩnh.

Mức tăng 2,5 điểm phần trăm ở hai robot là mô tả kết quả một lần thử;
chưa chứng minh cải thiện ổn định hoặc có ý nghĩa thống kê. Cần nhiều seed
huấn luyện và số episode đánh giá lớn hơn để kết luận chắc hơn.

Môi trường hỗ trợ 1–4 robot và đã kiểm tra rollout cho tất cả số lượng này;
chưa train model 3/4 robot. Chưa có thao tác PICKUP riêng hoặc cảm biến cục bộ:
món được nạp ở reset, observation chứa toàn bộ vị trí robot.

Không bảo đảm né hoàn toàn robot random hoặc tối ưu toàn cục. Khoảng cách
BFS tĩnh 26 bước chỉ là cận dưới, không phải đường tối ưu trong môi trường động.
State đầy đủ giữ logic Markov nhưng tăng nhanh theo số robot; đây là giới hạn
cần xử lý ở bước cải tiến tiếp theo. Không có action đứng yên cho agent chính.

Mở VS Code ở thư mục RL, chọn cấu hình Train/Demo dynamic (1 robot) hoặc
(2 robots). Demo hai robot với seed 42 hiện va chạm ở bước 2; đây là một
thất bại thật của policy. Nhấn R đổi episode/seed, Esc thoát và lưu kết quả.
