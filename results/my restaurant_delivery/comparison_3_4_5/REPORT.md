# So sánh robot động

So sánh một seed huấn luyện. Số episode train/đánh giá của từng model được lưu trong comparison.csv; đánh giá dùng epsilon=0.

| Robot động | Baseline thành công | Sau train | Va chạm động | State chưa học khi đánh giá |
|---|---:|---:|---:|---:|
| 3 | 58.8% | 58.6% | 41.4% | 99.5% |
| 4 | 49.2% | 49.2% | 50.8% | 100.0% |
| 5 | 42.0% | 42.0% | 58.0% | 100.0% |

Ba ảnh riêng so sánh đường học nằm cùng thư mục.

State chưa học dùng Q-value tĩnh khởi tạo. Khi tỷ lệ này là 100%, model đánh giá chưa sử dụng được Q-values động đã học. Đường train tăng khi epsilon giảm không tự chứng minh học né tốt. Số bước thấp có thể do va chạm sớm. Kết luận chắc hơn cần nhiều seed huấn luyện. State chứa toàn bộ vị trí của 4–5 robot gây quá nhiều tổ hợp; cần cân nhắc biểu diễn state có khả năng chia sẻ kinh nghiệm hoặc thuật toán xấp xỉ hàm nếu muốn cải thiện, thay vì chỉ tăng số episode.
