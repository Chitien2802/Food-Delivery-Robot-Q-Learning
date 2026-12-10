# Bốn bàn khách, mỗi lượt một đơn

Đã train model mới20.000 episode, chia5.000 lần cho từng bàn. State chứa
đích: (x,y,customer_id,mask8). Q khởi tạo0 cho cả4 đích, không dùng lại
model một đích để giả vờ đã học nhiều đích. Vẫn là hệ thống hybrid gồm BFS,
kiểm tra an toàn và Q-Learning; reward/bốn hành động giữ nguyên.

Các bàn: C1=(5,3), C2=(9,3), C3=(5,8), C4=(13,8). Tất cả là ô giao trống
cạnh bàn tĩnh. Khách đang nhận đơn được đánh dấu vàng, chỉ bàn đó có thể
kết thúc episode với+100. Mỗi lượt reset về bếp và tự nhận món.

## Đánh giá với3 robot random

500 lượt epsilon0,125 lượt/bàn, seed1.000.042..1.000.541:

| Bàn | Thành công | Tỷ lệ | Bước TB của lượt thành công | Va chạm động |
|---|---:|---:|---:|---:|
| C1 | 123/125 | 98,4% | 7,33 | 2 |
| C2 | 124/125 | 99,2% | 12,58 | 1 |
| C3 | 125/125 | 100% | 12,34 | 0 |
| C4 | 122/125 | 97,6% | 21,11 | 3 |

Tổng494/500 (98,8%), không timeout hoặc va chạm tĩnh. Planner-only đạt
495/500 (99%). Chênh lệch một lượt không chứng minh Q-Learning tốt hơn;
hiệu quả vẫn chủ yếu nhờ bộ lập đường và kiểm tra an toàn. Không bảo đảm
100% hoặc đường tối ưu trong tương lai ngẫu nhiên.

## Demo20 lượt

Lần kiểm tra seed42: đủ20 lượt, mỗi bàn5 lần, giao thành công20/20. Thứ tự:
C2,C3,C4,C1,C3,C2,C4,C1,C2,C3,C4,C1,C2,C3,C1,C4,C1,C2,C4,C3.
Đây là random cân bằng theo từng nhóm4, không lặp bàn ở hai lượt liền nhau.
Đổi seed đổi thứ tự và tình huống;20 lượt thành công không thay cho thống
kê500 lượt đánh giá ở trên.

Demo vẫn tự chuyển lượt, có popup +100 theo tên bàn hoặc reward âm nếu
va chạm. Bảng điểm ghi thành công từng bàn. Đã kiểm tra44 test, bao gồm
đích trong state/model, goal active đổi đúng, inactive stop không nhận+100,
thứ tự20 bàn cân bằng, planner không giữ đích cũ và model lưu/nạp đúng.

Chạy VS Code: Delivery FOUR TABLES: Demo 20 trips.
Chạy CMD từ thư mục code: python -m restaurant_delivery.four_customers --mode demo
Hướng dẫn: code/README_FOUR_CUSTOMERS.md.
