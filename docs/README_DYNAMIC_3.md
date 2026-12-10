# Huấn luyện 3 robot động và so sánh với 4–5 robot

Ba robot động là ba vật cản random, ngoài robot giao hàng. Môi trường vẫn
là nhà hàng 16x16; reward, chuyển động và thuật toán giữ cùng quy tắc.
CLI dynamic.py hiện mặc định --robots 3; có thể ghi đè bằng --robots 1..5.

## Chạy trong VS Code

Mở folder `D:\4 semester\RL`, Run and Debug, chọn
`Restaurant: Train dynamic (3 robots)`, rồi F5.
Sau train chọn `Restaurant: Demo dynamic (3 robots)` để xem.

## CMD / Anaconda Prompt

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.dynamic --robots 3 --episodes 20000 --eval-episodes 500 --prior "D:\4 semester\RL\output\my_first_training\q_table.npz"
python -m restaurant_delivery.dynamic --mode demo --robots 3
python -m restaurant_delivery.compare_dynamic --robots 3 4 5
```

Train mới, không tiếp tục model động cũ. Dùng Q-table tĩnh để khởi tạo như
hai trường hợp trước. Tham số: seed42, alpha0.2, gamma0.99, epsilon1->0.05,
decay0.9997, tối đa300 bước, 20.000 episode. Đánh giá500 lượt epsilon0 với
cùng dải seed1.000.042..1.000.541. Code so sánh kiểm tra các cấu hình này
khớp nhau trước khi tạo báo cáo. Một seed train chưa đủ kết luận thống kê.

## Output

- `output/my restaurant_delivery/robots_3_seed_42`: model, Q-table CSV,
  training/evaluation/baseline/config, ba biểu đồ học riêng, comparison.json.
- `output/my restaurant_delivery/comparison_3_4_5`: bảng comparison.csv,
  REPORT.md và ba ảnh so sánh riêng. Mỗi ảnh có ba đường 3/4/5 robot,
  không ghép ba graph vào một ảnh.

Kết quả 4/5 robot được đọc từ lần train trước, không train lại/ghi đè.
Chạy lại 3 robot cùng output sẽ ghi đè model và kết quả3 robot cùng tên.
Tỷ lệ thành công cao hơn khi giảm robot không tự chứng minh thuật toán
học động tốt hơn: phải so với baseline và xem unseen_state_fraction.
