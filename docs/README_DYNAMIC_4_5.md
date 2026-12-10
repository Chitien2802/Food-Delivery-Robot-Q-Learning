# Thử nghiệm với 4 hoặc 5 robot động

Một robot giao hàng học Q-Learning và **4 hoặc 5 robot khác** di chuyển
random. Tổng cộng lần lượt là 5 hoặc 6 robot trên bản đồ. `--robots` đếm
robot vật cản, không tính robot giao hàng.

## VS Code

Mở folder `D:\4 semester\RL`, nhấn Ctrl+Shift+D, chọn một trong:

- `Restaurant: Train dynamic (4 robots)`
- `Restaurant: Train dynamic (5 robots)`

Nhấn F5. Mỗi cấu hình chạy 20.000 episode, đánh giá 500 lượt, seed 42,
khởi tạo từ `output/my_first_training/q_table.npz`. Không dùng model một
robot làm model cho năm robot vì cấu trúc state khác nhau.

Sau train chọn `Restaurant: Demo dynamic (4 robots)` hoặc `(5 robots)`.
Model demo phải trùng số robot đã train. R: lượt mới; Esc: thoát và lưu.

## CMD / Anaconda Prompt

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.dynamic --robots 4 --episodes 20000 --eval-episodes 500 --prior "D:\4 semester\RL\output\my_first_training\q_table.npz"
python -m restaurant_delivery.dynamic --robots 5 --episodes 20000 --eval-episodes 500 --prior "D:\4 semester\RL\output\my_first_training\q_table.npz"
```

Chạy lần lượt. Không thêm dấu & trong CMD. Chạy lại cùng thư mục ghi đè
kết quả cùng tên; có thể chỉ định --output để tạo một lần thử khác.

## Output mặc định

```text
D:\4 semester\RL\output\my restaurant_delivery\
├── robots_4_seed_42\
└── robots_5_seed_42\
```

Không ghi đè kết quả một robot ở thư mục cha. Mỗi thư mục có model,
Q-table CSV, config, training CSV, ba ảnh riêng, evaluation, baseline và
`comparison.json`. Đường output được in ngay đầu chương trình.

## Cách đọc hiệu quả

- `learning_reward.png`: reward trung bình trượt 100 episode.
- `learning_success_rate.png`: tỷ lệ giao thành công trong lúc train.
- `learning_steps.png`: số bước, tính cả thất bại.
- `evaluation.json`: epsilon=0, không cập nhật Q, seed môi trường khác train.
- `baseline_evaluation.json`: policy trước học động, trên cùng tập seed.
- `comparison.json`: chênh lệch thành công sau train, bằng điểm phần trăm.
- `unseen_state_fraction`: tỷ lệ bước đánh giá gặp state chưa được học.

State chứa toàn bộ vị trí có thứ tự của các robot. Số tổ hợp tăng rất nhanh
khi thêm robot. Nếu phần lớn state đánh giá chưa gặp, policy chủ yếu dùng
Q-value tĩnh khởi tạo. Đường học đi lên cũng có thể do epsilon giảm;
**không chỉ nhìn đường train để kết luận robot đã học né tốt**.

Không có cam kết đạt 100% hoặc đường tối ưu động. Va chạm robot random có
thể xảy ra ngay cả với epsilon=0. So sánh 4/5 robot là phép thử giới hạn
Q-Learning dạng bảng hiện tại. Kết luận chắc hơn cần nhiều seed huấn luyện.

## So sánh sau khi train cả hai trường hợp

```bat
python -m restaurant_delivery.compare_dynamic
```

Lưu comparison.csv, REPORT.md và ba ảnh riêng trong
`output/my restaurant_delivery/comparison_4_5`. Mỗi ảnh có hai đường, một
cho 4 robot và một cho 5 robot. Không cần train lại khi tạo các ảnh này.
