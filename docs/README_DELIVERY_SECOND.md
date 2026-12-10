# Delivery second: đổi đường khi bị robot khác chắn

Code chính: `restaurant_delivery/delivery_second.py`.
Output mặc định được khai báo trong code:
`D:\4 semester\RL\output\my delivery second`.

## Hành vi thực hiện

1. Nhận bản đồ tĩnh và tọa độ hiện tại của các robot; không nhận ảnh camera.
2. Xem các ô đang có robot là bị chắn, tính lại khoảng cách BFS đến khách.
3. Xét các ô mà robot khác có thể đến ở bước kế tiếp: STAY hoặc bốn hướng
   hợp lệ. Không đọc hành động tương lai hoặc RNG của môi trường.
4. Ưu tiên hướng không thể va chạm trong bước kế tiếp theo tập khả năng đó.
5. Trong các hướng cùng mức an toàn, ưu tiên đường ngắn nhất trên snapshot.
6. Q-Learning/epsilon-greedy chọn giữa các hướng còn lại, cập nhật bằng
   reward thực tế. Target bootstrap chỉ xét các hướng hợp lệ kế tiếp.
7. Sau mỗi bước robot khác di chuyển random, lập lại đường từ đầu.

Đây là **hybrid BFS + kiểm tra an toàn + Q-Learning**, không phải Q-Learning
thuần tự học toàn bộ việc đổi đường. Agent không lấy thông tin chuyển động
tương lai; dữ liệu đầy đủ hiện tại là giả định quan sát của môi trường.

## Reward và kết thúc

Reward giữ nguyên, loại trừ nhau, không reward shaping:
giao thành công +100; va chạm tĩnh -10; va chạm động -20; ngoài bản đồ -5;
bước thường -1. Va chạm động ưu tiên hơn giao hàng nếu xảy ra cùng bước.
Chỉ bốn hướng, không có WAIT mới. Thức ăn tự nạp tại bếp lúc reset.
Thành công/va chạm động: terminated; hết300 bước: truncated.

Bộ điều khiển chặn đa số hành động không hợp lệ trước khi thực hiện;
không thay reward nếu hành động sai thực sự xảy ra. Khi không có hướng
an toàn, chọn rủi ro ước tính nhỏ nhất và ghi `minimum_risk`. Không bảo đảm
an toàn khi bị bao vây, không biết trước người khác sẽ đi đâu. Rủi ro dương
là xấp xỉ vì chuyển động các robot bị ràng buộc xung đột lẫn nhau.
BFS tối ưu trên ảnh chụp trạng thái hiện tại, không bảo đảm đường tối ưu
toàn cục khi robot khác sẽ chuyển động. Ưu tiên an toàn có thể tăng số bước.

## VS Code

Mở folder `D:\4 semester\RL`, Ctrl+Shift+D, chọn:

- `Delivery SECOND: Train (3 robots)` rồi F5.
- Train xong: `Delivery SECOND: Demo (3 robots)` rồi F5.

Các dấu chấm vàng là đường dự kiến, được tính lại khi trạng thái thay đổi.
Demo tự chạy20 episode, dừng1,5 giây giữa các lượt để xem reward rồi tự
reset. Space tạm dừng/tiếp tục; Esc thoát và lưu log. Sau lượt20, chương
trình giữ kết quả1,5 giây rồi tự đóng. Không chọn các cấu hình train cũ.

## CMD / Anaconda Prompt

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.delivery_second --mode train --episodes 20000
python -m restaurant_delivery.delivery_second --mode demo
python -m restaurant_delivery.delivery_second --mode demo --demo-episodes 20 --fps 6 --pause-seconds 1.5
python -m restaurant_delivery.verify_second
```

Không thêm & trong CMD. Không chạy trực tiếp file bằng Run Python File.
Model cũ vẫn được giữ riêng; chạy lại cùng output second sẽ ghi đè cùng tên.

## Output

- hybrid_q_table.npz, q_table.csv: Q-values kèm metadata bộ điều khiển.
- config.json: tham số, reward và giải thích rõ vai trò BFS/Q-Learning.
- training.csv; ba ảnh learning_reward/success_rate/steps.png lưu riêng.
- training_trace.csv: ba episode đầu và mỗi1000 episode, ghi hành động,
  state trước/sau, reward, hướng được xét, trạng thái bị chắn và đường dự kiến.
- hybrid_evaluation.csv/json, evaluation_trajectory.csv: đánh giá500 lượt.
- planner_only_evaluation.csv/json: cùng bộ lập đường nhưng chọn ngẫu nhiên
  khi nhiều hướng cùng mức an toàn/độ dài; đo đóng góp bổ sung của Q-table.
- comparison.csv/json: hybrid, planner-only, static Q-only và Q-only cũ
  (nếu model local3 seed42 còn tồn tại). Cùng seed đánh giá/giới hạn bước.
- evaluation.json/csv: tên tắt của kết quả hybrid cho các lượt chạy mới.
- demo_trajectory.csv/demo_final.png: lưu khi thoát demo bình thường.
- demo_episodes.csv: số bước, reward tổng, thành công/va chạm/timeout và
  seed mỗi lượt. Lưu ngay sau mỗi lượt hoàn tất.
- demo_summary.json: tổng kết số lượt yêu cầu/thực hiện, tỷ lệ thành công,
  số va chạm, reward và số bước trung bình; ghi rõ nếu dừng sớm bằng Esc.
- demo_first_result.png: ảnh reward ở cuối lượt đầu; demo_final.png là
  ảnh tổng kết lượt cuối. Demo dùng epsilon0, không train lại hoặc sửa model.

Reward được hiển thị ngay: giao thành công +100 màu xanh; va chạm động
-20, tĩnh-10, ra ngoài-5 màu đỏ. Bước thường-1 hiện ở bảng điểm phía dưới.
Reward của bước cuối khác tổng reward episode; ví dụ26 bước thành công
có popup+100 nhưng tổng75. Timeout hiển thị reward thực của bước cuối,
không tự phạt thêm. Demo và train có cùng luật reward.

Muốn kiểm tra nhanh tự động không mở cửa sổ:
`python -m restaurant_delivery.delivery_second --mode demo --headless --demo-episodes 20 --pause-seconds 0`.
Không dùng --headless nếu muốn quan sát cửa sổ.
- front_blocked_test_*: kiểm tra có điều khiển, robot ở(2,1) chắn trước
  agent(1,1), bước đầu phải chuyển DOWN và đến khách không va chạm.
  Các robot của riêng test này đứng yên; không dùng test đó thay thống kê random.

Đánh giá thành công của hybrid không tự chứng minh Q-Learning học tốt hơn:
phải đọc cả planner-only và các baseline. Các seed đánh giá dùng chung là
1.000.042..1.000.541, khác seed train; kết quả vẫn chỉ trên bản đồ cố định.
