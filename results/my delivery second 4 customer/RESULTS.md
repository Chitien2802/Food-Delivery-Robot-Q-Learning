# Delivery second — kết quả và giới hạn

Đã train20.000 episode, seed42, ba robot random, cùng reward ban đầu:
giao+100; va chạm tĩnh-10; va chạm động-20; ra ngoài-5; bước thường-1.
Giữ bốn hướng; không thêm WAIT. Alpha0.2, gamma0.99, epsilon1->0.05.

## Hệ thống thực hiện

Đọc tọa độ hiện tại, coi ô có robot là bị chắn, lập lại đường BFS mỗi bước.
Ưu tiên hướng không nằm trong mọi khả năng di chuyển một bước của các
robot khác, rồi hướng có khoảng cách snapshot ngắn nhất. Q-Learning chọn
giữa các hướng còn lại; epsilon khám phá trong chính tập này. Cập nhật Q
bằng reward thực tế và max Q của các hướng admissible kế tiếp, không shaping.

Đây là hybrid lập đường + kiểm tra an toàn + Q-Learning. Không phải toàn bộ
hành vi được Q-Learning tự học. Không dùng tương lai/RNG của môi trường.
Phần lập đường có toàn bộ tọa độ robot hiện tại, Q-state chỉ là x,y,mask8.

## Đánh giá500 lượt, epsilon0

Các policy dùng cùng dải seed môi trường1.000.042..1.000.541 và cap300 bước.
Policy cũ là local Q-only seed42 đã train trước, không phải trung bình3 seed.

| Policy | Thành công | Va chạm động | Bước TB khi thành công | Reward TB |
|---|---:|---:|---:|---:|
| Hybrid sau train | 494/500 (98,8%) | 6/500 (1,2%) | 28,14 | 71,582 |
| Cùng planner, không dùng Q để xếp hạng | 492/500 (98,4%) | 8/500 (1,6%) | 28,75 | 70,594 |
| Q-only local cũ, seed42 | 400/500 (80%) | 99/500 (19,8%) | 34,79 | 42,372 |
| Q tĩnh, không tránh động | 294/500 (58,8%) | 206/500 (41,2%) | 26,00 | 31,016 |

Hybrid và planner-only đều không timeout, không va chạm tĩnh/ra ngoài.
Q-only local cũ có1 timeout và111 lần va chạm tĩnh.

Chênh hybrid/planner-only chỉ2 lượt/500: chưa chứng minh Q-learning đóng
góp lớn hay có ý nghĩa thống kê. Hiệu quả chủ yếu đến từ replanning/safety.
Đường train cao ngay đầu vì bộ lập đường đã hoạt động, không phải bằng
chứng robot đã tự học điều hướng từ đầu.

Hybrid có388 bước gặp robot chắn một hướng ngắn nhất tĩnh, và37 bước không
có hướng được chứng nhận an toàn theo bộ kiểm tra. Sáu va chạm đều xảy ra
ở các bước được ghi minimum_risk. Không có va chạm ở bước đánh dấu safe
trong tập đánh giá này. Kiểm tra từng bước trong evaluation_trajectory.csv.

## Kiểm chứng bị chắn phía trước

35 test đã vượt qua: robot chắn trước buộc đổi hướng; đường snapshot tránh
ô đang bị chiếm; kiểm tra mọi đề xuất chuyển động một bước ở fixture nhỏ;
đổi chỗ; bộ điều khiển không đọc/tiêu thụ RNG tương lai; target Q không
bootstrap qua hướng không admissible; reward chính xác; lưu/nạp model.

Test front_blocked_test_* dùng cùng bản đồ nhưng robot vật cản cố ý đứng
yên để tạo chắn đường có kiểm soát. Agent ở(1,1), ô trước(2,1) có robot,
chọn DOWN, đến khách sau26 bước, không va chạm. Đây là regression test,
không thay thế đánh giá robot random500 lượt phía trên.

## Không bảo đảm

BFS tối ưu cho snapshot đang thấy, không tối ưu toàn cục tương lai ngẫu nhiên.
Không có hướng an toàn khi bị bao vây thì vẫn có rủi ro: không tự thêm WAIT,
không giấu va chạm, không kết thúc sớm bằng điều kiện mới. Không tuyên bố
thành công100%, camera perception hoặc Q-learning thuần tự học mọi đường vòng.

Code chính: code/restaurant_delivery/delivery_second.py.
VS Code: Delivery SECOND: Train (3 robots) hoặc Delivery SECOND: Demo (3 robots).
Output mặc định: D:\4 semester\RL\output\my delivery second.
Hướng dẫn: code/README_DELIVERY_SECOND.md.
