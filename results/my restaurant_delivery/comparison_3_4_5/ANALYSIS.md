# Kết quả 3 robot so với 4 và 5 robot

Đã train mới 3 robot: 20.000 episode, seed42, 300 bước tối đa, alpha0.2,
gamma0.99, epsilon1->0.05, decay0.9997. Cùng Q-table tĩnh khởi tạo với hai
model4/5; các mảng prior đã được kiểm tra bằng nhau. Model4/5 được đọc từ
kết quả trước, không train lại hoặc ghi đè.

Đánh giá mỗi model500 episode, epsilon0, không cập nhật Q, dùng dải seed
1.000.042..1.000.541. Số robot thay đổi làm thay đổi bài toán; cùng seed
không có nghĩa các quỹ đạo ngẫu nhiên giữa số lượng robot là giống nhau.

| Robot vật cản | Giao thành công | Va chạm động | Reward TB | Bước TB khi thành công | Baseline thành công |
|---|---:|---:|---:|---:|---:|
| 3 | 293/500 (58,6%) | 207/500 (41,4%) | 30,792 | 26 | 58,8% |
| 4 | 246/500 (49,2%) | 254/500 (50,8%) | 20,744 | 26 | 49,2% |
| 5 | 210/500 (42%) | 290/500 (58%) | 13,752 | 26 | 42% |

Không có timeout hay va chạm tĩnh trong các tập đánh giá này.

Giảm từ4 xuống3 robot tăng tỷ lệ thành công quan sát9,4 điểm phần trăm;
giảm từ5 xuống3 tăng16,6 điểm phần trăm. Nhưng không phải bằng chứng thuật
toán học né tốt hơn: so với baseline của chính bài toán3 robot, sau train
giảm0,2 điểm phần trăm (chênh đúng1 lượt/500). Một lần thử không đủ kết
luận suy giảm có ý nghĩa thống kê.

Model3 lưu569.628 state. Có99,542% bước đánh giá gặp state chưa được cập
nhật và phải dùng Q-value tĩnh khởi tạo. Model4/5 là100%. Số state3 lớn
hơn4/5 không chứng minh kém hiệu quả bộ nhớ: robot có thể sống/di chuyển
lâu hơn trước khi va chạm, sinh nhiều state hơn.

Ba ảnh compare_*.png là biểu đồ train, trung bình trượt100 episode.
Tỷ lệ thành công3 robot thường cao nhất, 5 robot thấp nhất. Reward có
cùng xu hướng. Số bước train5 robot có thể thấp hơn3 vì va chạm kết thúc
episode sớm; không thể coi đó là đường đi hiệu quả hơn.

Kết luận: ba robot dễ hơn bốn/năm nhưng Q-table full-state hiện tại chưa
chia sẻ kinh nghiệm tốt giữa các cấu hình vị trí động. Chưa chứng minh
tổng quát hóa. Bước cải tiến cần xét biểu diễn state/chia sẻ kinh nghiệm,
thay vì chỉ tăng số episode; đo nhiều seed trước khi kết luận chắc hơn.
