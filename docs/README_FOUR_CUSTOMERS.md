# 20 lượt, mỗi lượt một trong bốn bàn khách hàng

Code chính: `restaurant_delivery/four_customers.py`.
Mỗi lượt robot bắt đầu ở bếp, tự nhận một món, chỉ giao cho bàn được chỉ
định. Kết thúc lượt thì tự quay về trạng thái bếp cho lượt kế tiếp; không
mô phỏng đường quay về. Vẫn có3 robot vật cản random trên bản đồ16x16.

## Bốn điểm giao

| Bàn | Tọa độ (x,y) | Vị trí |
|---|---|---|
| C1 | (5,3) | Cạnh bàn phía trên bên trái |
| C2 | (9,3) | Cạnh bàn phía trên ở giữa |
| C3 | (5,8) | Cạnh bàn phía dưới bên trái |
| C4 | (13,8) | Cạnh bàn phía dưới bên phải |

Các điểm giao là ô trống cạnh bàn, không nằm trong vật cản. Bàn được giao
hiện màu vàng và ghi rõ ở tiêu đề; các điểm còn lại vẫn hiện C1..C4.
Đi qua bàn không được chỉ định không kết thúc episode và không nhận+100.
Reward, bốn hành động, luật va chạm giữ như bản delivery_second.

## Thứ tự ngẫu nhiên, có kiểm soát độ phủ

20 lượt được xáo trộn theo từng nhóm4 bàn: mỗi bàn xuất hiện5 lần, không
lặp bàn ở hai lượt liền nhau. Đây là random cân bằng, không phải20 lần
bốc độc lập có thể bỏ sót một bàn. Đổi --seed sẽ đổi thứ tự và chuyển động.
Vẫn chỉ giao một bàn trong một lượt, không giao cả4 trong cùng lượt.

## Run

VS Code mở folder RL, Ctrl+Shift+D, chọn
`Delivery FOUR TABLES: Demo 20 trips` rồi F5.

CMD / Anaconda Prompt:

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.four_customers --mode demo
```

Tự chạy20 lượt, nghỉ1,5 giây sau mỗi kết quả; Space pause, Esc lưu/thoát.
Popup giao hàng ghi cụ thể bàn, ví dụ DELIVERED TO TABLE C2 +100.
Bảng điểm ghi số món giao thành công theo từng bàn. Khi lỗi vẫn hiện reward âm.

Train lại nếu muốn:

```bat
python -m restaurant_delivery.four_customers --mode train --episodes 20000
```

Hoặc F5 với `Delivery FOUR TABLES: Train (3 robots)`.

## Model và logic

State Q = (agent_x, agent_y, customer_id, mask8). customer_id trong model
là0..3, trong CSV/hình ảnh báo cáo là1..4. Observation môi trường là các
tọa độ agent/robot rồi customer_id ở cuối. Planner chỉ đọc các cặp tọa độ
robot, và được tạo lại cho đích mới sau mỗi reset, tránh giữ nhầm đích cũ.

Model mới train từ Q=0 cho cả4 đích, không dùng lại Q-table của một đích
để giả vờ đã học4 đích. 20.000 episode chia5.000 cho mỗi bàn. Đây vẫn là
hybrid BFS/kiểm tra an toàn/Q-Learning; không phải Q-Learning thuần. Đường
ngắn nhất là snapshot hiện tại; không cam kết tối ưu toàn cục tương lai.

## Output

`D:\4 semester\RL\output\my delivery second\four_customers`

- four_customer_q_table.npz, q_table.csv, config.json, training.csv.
- Ba ảnh learning_reward/success_rate/steps.png, mỗi graph một file.
- evaluation.json/csv, evaluation_by_customer.csv: đánh giá500 lượt,
  125 lần/bàn, ghi kết quả riêng từng bàn.
- planner_only.json/csv và planner_only_by_customer.csv: đối chứng bỏ xếp hạng Q.
- demo_episodes.csv: mỗi lượt ghi customer_id, goal_x, goal_y và reward.
- demo_summary.json: thứ tự20 bàn, tỷ lệ thành công tổng và theo từng bàn.
- demo_trajectory.csv: state/action/reward/đường dự kiến và bàn đích từng bước.
- demo_first_result.png, demo_final.png, four_customer_layout.png.

Kết quả một bàn trước được giữ nguyên ở thư mục cha. Chạy lại cùng output
bốn bàn sẽ ghi đè các file cùng tên; dùng --output nếu muốn giữ run riêng.
