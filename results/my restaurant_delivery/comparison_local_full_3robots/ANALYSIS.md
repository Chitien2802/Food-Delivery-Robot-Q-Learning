# Phân tích state gọn so với full-state

## Thiết kế

Ba robot vật cản, một robot giao hàng; nhà hàng16x16. Hai cách mã hóa
state dùng cùng luật môi trường, reward, bốn hành động và Q tĩnh khởi tạo.
Đã so sánh ba seed42,43,44 cho mỗi cách;20.000 episode/model, tối đa300
bước, alpha0.2, gamma0.99, epsilon1->0.05, decay0.9997.

Model full42 đọc từ lần trước; năm model còn lại train mới. So sánh đã
kiểm tra các mảng prior và tham số khớp nhau. Mỗi model đánh giá500 lượt
epsilon0 trên cùng dải seed1.000.042..1.000.541, không cập nhật Q-table.

## Kết quả trung bình qua ba seed train

| Chỉ số | Full-state | Local-state |
|---|---:|---:|
| Thành công | 58,67% | 77,60% |
| Va chạm động | 41,33% | 20,93% |
| Timeout | 0% | 1,47% |
| Bước trung bình của lượt thành công | 26,00 | 38,87 |
| Reward trung bình | 30,87 | 32,93 |
| State chưa học khi đánh giá | 99,565% | 0,060% |
| Số state Q đã cập nhật | 567.622 | khoảng2.059 |

Local tăng18,93 điểm phần trăm thành công và giảm20,40 điểm phần trăm
va chạm động trong tập đánh giá này. Số state Q giảm khoảng276 lần.

Tỷ lệ thành công local theo seed:42=80%;43=74%;44=78,8%.
Full tương ứng:58,6%;58,8%;58,6%. Local cải thiện ở cả ba seed.
Độ lệch chuẩn theo seed train:local3,17 điểm phần trăm;full0,12 điểm.
Các model dùng chung tập đánh giá nên không coi3x500 là1.500 tình huống
độc lập. Chưa chứng minh tổng quát sang bản đồ mới hoặc4–5 robot.

## Giới hạn và đánh đổi

Đây là cải thiện khả năng giao thành công và giảm va chạm động, chưa phải
cải thiện toàn diện về đường/thời gian. Local có đường vòng, va chạm tĩnh
và timeout. Seed43 đặc biệt có bước thành công trung bình48,00, timeout4,2%
và reward13,712, thấp hơn full-state. Reward trung bình qua seed tăng ít
và biến động lớn (SD16,64 ở local so với0,13 ở full).

Tổng số va chạm tĩnh trong500 lượt:local lần lượt111,155,78;full đều0.
Chưa thể gọi policy mới là né hoàn hảo. Khi không có action WAIT, một số
hành vi đứng tại chỗ có thể xuất hiện do chọn hướng bị vật cản tĩnh chặn;
không được tự xem đó là thành công về điều hướng.

Local key chỉ giữ vị trí agent và robot ở8 ô sát bên; các robot ở xa hoặc
đổi nhãn không tạo state mới. Điều này chia sẻ kinh nghiệm tốt hơn nhưng
gộp nhiều trạng thái khác nhau, làm mất thông tin dự báo. Không bảo đảm
tính Markov hoặc hội tụ Q-learning dạng bảng chính xác.

## Cách đọc ba ảnh

`compare_success_rate.png`: local thường cao hơn, phù hợp kết quả đánh giá.
`compare_steps.png`: local nhiều bước hơn; full còn kết thúc sớm do va chạm.
`compare_reward.png`: local không vượt trội ổn định trong train; kết quả
này phản ánh chi phí đi vòng/va chạm/timeout và epsilon khám phá.

Mỗi đường là trung bình trượt100 episode, rồi lấy mean qua ba seed train.
Vùng tô là +/-1 SD theo seed, không phải khoảng tin cậy thống kê.

## Chạy lại

Code chính vẫn là dynamic.py với --encoding local. VS Code chọn
Restaurant: Train LOCAL state (3 robots); xem robot bằng Demo LOCAL state.
Chi tiết và câu lệnh tại code/README_LOCAL_STATE.md.
