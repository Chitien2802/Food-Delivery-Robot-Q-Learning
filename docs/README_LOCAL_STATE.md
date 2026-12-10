# Q-Learning với state gọn, 3 robot động

## Thay đổi

Môi trường vẫn trả toàn bộ vị trí để mô phỏng và kiểm tra. Agent mã hóa
observation thành `(agent_x, agent_y, mask8)` trước khi truy cập Q-table.
Mask chỉ ghi nhận robot động trong 8 ô lân cận, không ghi ID hay robot xa.
Thứ tự bit: NW,N,NE,W,E,SW,S,SE; mask nằm trong 0..255.

Robot ở xa thay vị trí hoặc đổi nhãn D1/D2 không tạo key mới khi cảnh gần
agent giống nhau. Giữ vị trí agent vì bản đồ và khách cố định. Không thay
reward, hành động, luật va chạm, robot random hoặc thêm lớp né thủ công.
Không dùng BFS để điều khiển. Q khởi tạo từ policy tĩnh giống thí nghiệm cũ.

Local observation có thể gộp các trạng thái đầy đủ khác nhau; thiếu thông
tin ngoài 8 ô, vì vậy không bảo đảm tính Markov hoặc hội tụ Q-Learning.
Tỷ lệ thành công và số bước phải đo thực tế; không bảo đảm tránh hoàn toàn.

## Run trong VS Code

Mở folder RL. Ctrl+Shift+D, chọn:

- `Restaurant: Train LOCAL state (3 robots)` rồi F5.
- Train xong: `Restaurant: Demo LOCAL state (3 robots)` rồi F5.

Đây vẫn là `dynamic.py`, chạy dạng module với `--encoding local`.
Các cấu hình full-state cũ vẫn được giữ để làm đối chứng.

## CMD / Anaconda Prompt

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.dynamic --encoding local --robots 3 --episodes 20000 --eval-episodes 500 --seed 42 --eval-seed 1000042 --prior "D:\4 semester\RL\output\my_first_training\q_table.npz"
python -m restaurant_delivery.dynamic --mode demo --encoding local --robots 3 --seed 42
```

Output: `D:\4 semester\RL\output\my restaurant_delivery\local_robots_3_seed_42`.
Đổi --seed thành43/44 sẽ lưu model riêng tương ứng. Chạy lại cùng seed/path
sẽ ghi đè cùng tên. Dùng --output nếu cần giữ lần train cũ.

## Thiết kế so sánh đã thực hiện

- Ba seed train:42,43,44; mỗi seed20.000 episode.
- Cả local và full có cùng alpha0.2, gamma0.99, epsilon1->0.05,
  decay0.9997, tối đa300 bước, cùng mảng Q tĩnh khởi tạo.
- Mỗi model đánh giá500 lượt, epsilon0, không cập nhật Q.
- Mọi model dùng cùng seed đánh giá1.000.042..1.000.541.
- Model full42 được đọc từ lần train trước; các model khác được train mới.
- Không chọn seed tốt nhất để tính trung bình; báo cáo cả ba seed.
- Cùng seed đánh giá là cùng khởi đầu và nguồn random, nhưng hành động
  khác nhau có thể tạo quỹ đạo khác nhau. Các tập đánh giá được dùng chung,
  không coi3x500 là1.500 mẫu hoàn toàn độc lập.

Tạo lại bảng và ba ảnh so sánh (không train lại):

```bat
python -m restaurant_delivery.compare_encodings --robots 3 --seeds 42 43 44
```

Output ở `output/my restaurant_delivery/comparison_local_full_3robots`:
per_seed.csv, aggregate.json, REPORT.md, compare_reward.png,
compare_success_rate.png, compare_steps.png. Ba graph lưu riêng.
Đường là mean theo seed train; vùng tô là +/-1 độ lệch chuẩn theo seed,
không phải khoảng tin cậy của các episode độc lập.

Model format v2 lưu encoding; loader vẫn đọc model full-state v1 cũ.
Model local cần đúng bản đồ/số robot. Q-table CSV có cộtlocal_obstacle_mask.
Tình huống mới chưa học vẫn dùng Q tĩnh làm fallback, giống bản full.
