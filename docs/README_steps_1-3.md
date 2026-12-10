# Robot giao do an - Buoc 1

Moi truong nha hang tinh 16x16, ke thua MiniGrid. Da co Q-Learning
cho ban do tinh; chua co robot dong. Robot tu dong nhan mon khi reset.

## Chay trong CMD / Anaconda Prompt

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.demo
```

Mui ten / WASD: di chuyen; R: reset; Esc: thoat.
Sau ket thuc episode, nhan R de bat dau lai. Moi lan reset la mot episode.
Khong giu phim de tranh nhieu buoc ngoai y muon.

Chay BFS de kiem tra duong di (khong phai ket qua hoc):

```bat
python -m restaurant_delivery.demo --mode bfs
python -m restaurant_delivery.demo --mode bfs --headless
python -m unittest discover -s tests -v
```

Co the chay `run_restaurant.cmd` tu Anaconda Prompt.
MiniGrid phai duoc cai trong restaurant-rl nhu cac buoc truoc.

## Quy tac

- Action: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT; toa do (x,y), y tang xuong duoi.
- Ban do co tuong vien, ben trong 14x14 o. K=(1,1), G=(14,14).
- K: bep; G: o giao cho khach; T: ban; P: cay; # : tuong.
- Khach hang duoc bieu dien boi diem giao G, khong co vat can tai G.
- Reward loai tru nhau: thanh cong +100; tinh -10; ra ngoai -5; buoc thuong -1.
- Va cham / ra ngoai: dung tai cho, van tinh mot buoc.
- Mac dinh 300 buoc/episode; `--max-steps 100` de doi.
- Thanh cong: terminated; het buoc: truncated. Thanh cong uu tien o buoc cuoi.
- State tra ve la NumPy [x,y], MultiDiscrete([16,16]). Ban do va dich co dinh,
  khong co vat can dong, huong nhin khong anh huong hanh dong.
- Tuong vien ngan ra ngoai tren ban do mac dinh: co di vao tuong nhan -10.
  Nhan -5 chi khi toa do dich nam ngoai 0..15 (kiem tra bang ban do test mo).

## Output

Mac dinh: `D:\4 semester\RL\output\restaurant_delivery`.
`restaurant_initial.png`, `restaurant_final.png`, `trajectory.csv`, `summary.json`.
Moi lan chay ghi de ket qua cung ten. Dung `--output "duong_dan_khac"` de giu run rieng.
CSV luu tat ca buoc, kem so episode; JSON tong hop episode cuoi.
Hinh anh duoc luu dau/cuoi run; CSV/JSON duoc luu khi thoat binh thuong.

## Q-Learning va epsilon-greedy (buoc 2)

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.train --episodes 5000 --seed 42
python -m restaurant_delivery.demo --mode learned --output "D:\4 semester\RL\output\restaurant_delivery\learned_demo"
```

Train can NumPy va matplotlib; neu thieu: `python -m pip install matplotlib`.
Q-table kich thuoc (16,16,4), thu tu [x,y,action]. Action 0=UP, 1=DOWN,
2=LEFT, 3=RIGHT. Khoi tao 0, khong khoi tao bang BFS va khong mask hanh dong
va cham. Voi xac suat epsilon, chon ngau nhien mot trong 4 huong; con lai
chon Q lon nhat. Neu bang nhau thi chon ngau nhien trong nhom dong hang.

Mac dinh alpha=0.2, gamma=0.99, epsilon ban dau=1, nhan 0.995 sau moi
episode, san=0.05. Q cap nhat sau moi buoc. Thanh cong: target=reward;
chua ket thuc: target=reward+gamma*max Q(next_state). Timeout chi cat luot
lay mau, van bootstrap (muc tieu giao hang khong phai bai toan co deadline).
Moi episode quay lai bep, giu Q-table. Moi lenh train moi khoi tao lai Q.

Output mac dinh: `output\restaurant_delivery\q_learning\seed_42`:
- q_table.npz: model de nap lai, kem ban do/thu tu action/reward.
- q_table.csv: tung o va 4 Q-values, mo bang Excel; cot tile cho biet vat can.
- visit_counts.npy: so lan tung cap state-action duoc tham.
- training.csv: reward, epsilon, success, steps, va cham cua moi episode.
- learning_reward.png: trung binh truot reward.
- learning_success_rate.png: ty le thanh cong trung binh truot.
- learning_steps.png: so buoc trung binh truot (tat ca episode).
- evaluation.csv/json: 100 luot epsilon=0, khong cap nhat Q.
- config.json: tham so da dung.

`--episodes 100` de chay thu nhanh; khong bao dam hoc tot. Dung `--output`
de tach cac thu nghiem. Moi lan chay cung output se ghi de. Model mac dinh
cua demo la seed_42; dung `--model "duong_dan\q_table.npz"` de doi.
Trong replay learned, hanh dong den tu Q-table, BFS chi la doi chung.
Ket qua danh gia chi ap dung ban do/bep/khach co dinh, khong chung minh
tong quat hoa sang ban do khac hay vat can dong. Chua can sua repo tham khao.

## Buoc tiep theo

Them robot random, mo rong state va kiem tra va cham dong. Thao tac PICKUP
tuong minh se duoc them sau; hien tai chi co 4 hanh dong dieu huong.

## Buoc 3: robot random (1 den 5)

Moi truong: `dynamic_environment.py`; sparse Q-table: `dynamic_q_learning.py`;
train/evaluate/demo: `dynamic.py`. Ban tinh va output cu van dung duoc.

```bat
conda activate restaurant-rl
cd /d "D:\4 semester\RL\code"
python -m restaurant_delivery.dynamic --robots 1 --episodes 20000 --prior "D:\4 semester\RL\output\my_first_training\q_table.npz"
python -m restaurant_delivery.dynamic --mode demo --robots 1
```

Trong VS Code mo folder RL, Run and Debug -> Restaurant: Train dynamic (1 robot),
sau do Restaurant: Demo dynamic (1 robot). R bat dau episode moi, Esc thoat.
Chay train truoc demo. Co cau hinh rieng cho 2 robot. Doi `--robots` thanh
2,3,4,5 de mo rong; phai train model rieng cho moi so robot. Khong nap model
1 robot cho 2 robot. Khong can tao/cai them repo.

Quy tac chinh:
- Agent van chi co 4 huong; robot random chon deu trong cac o ke hop le va
  dung yen. Khong xuyen tinh; co the di qua bep/Goal sau luc spawn.
- Cac robot spawn khac nhau tren o trong, khong tai bep/Goal, doi moi episode.
- Chuyen dong dong thoi. Robot random co the di vao agent.
- Va cham cung o hoac doi cho agent/robot: -20 va terminated. Neu dong
  thoi den Goal thi va cham uu tien; khong tinh giao thanh cong.
- Robot random tranh chong len nhau bang huy cac de xuat xung dot;
  xu ly lai den khi het xung dot, ke ca doi cho va chan day chuyen.
- Va cham tinh -10/ra ngoai -5 giu nguyen vi tri agent, nhung robot khac
  van di chuyen. Moi action deu tinh mot buoc. Khong co action WAIT cho agent.
- Do an tu nap luc reset; robot random bat dau di chuyen tu action dau.
- State day du: (agent_x,agent_y,D1_x,D1_y,...). Moi robot co ID co dinh
  trong episode. Moi action random chi phu thuoc vi tri hien tai, khong co
  van toc an, nen state chua thong tin can thiet cho chuyen tiep.
- Timeout van bootstrap, va cham dong/thanh cong khong bootstrap.

`--prior` la transfer initialization tu Q-table tinh (khong phai BFS).
State chua gap su dung gia tri Q tinh. Khi gap state, cap nhat rieng cho
state dong do. Bo `--prior` de train tu 0. Evaluation khong them state/Q.
Day la tabular Q-learning, khong phai deep RL. Day du state giup ro logic
nhung 2-4 robot lam tang so state rat nhanh; khong bao dam thanh cong 100%.

Output mac dinh moi: `D:\4 semester\RL\output\my restaurant_delivery`.
Duong dan duoc khai bao bang DEFAULT_DYNAMIC_OUTPUT trong dynamic.py.
Train/demo bang VS Code cung dung thu muc nay. Chay lai se ghi de file cung
ten, ke ca khi doi so robot; dung --output de tach cac lan thu nghiem.
- dynamic_q_table.npz: Q-table sparse, prior, ban do, so robot.
- q_table.csv: cac state da gap va 4 Q-values.
- training.csv, config.json, 3 learning_*.png rieng nhu ban tinh.
- evaluation.csv/json: epsilon=0, seed environment danh gia khac train.
- baseline_evaluation.csv/json: cung tap seed, policy khoi tao truoc khi hoc
  dong. Neu co prior thi day la policy tinh; neu khong co prior thi la random
  tie-breaking giua 4 Q=0. Dung de xem train dong co cai thien thuc te khong.
- unseen_state_fraction: ty le buoc danh gia gap state chua co trong Q-table.
  Cao nghia la nhieu buoc phai dung prior thay vi gia tri da hoc dong.
- demo_trajectory.csv, dynamic_demo_final.png: luu khi thoat demo binh thuong.

Danh gia lai model da luu:
```bat
python -m restaurant_delivery.dynamic --mode evaluate --robots 1 --eval-episodes 500 --seed 2026 --model "D:\4 semester\RL\output\restaurant_delivery\dynamic\robots_1_seed_42\dynamic_q_table.npz" --output "D:\4 semester\RL\output\dynamic_eval_seed2026"
```

BFS tinh chi la can duoi 26 buoc; khong phai loi giai toi uu khi co robot
random. Bao cao success, collision, timeout va so buoc cac luot thanh cong.
Chi doi seed danh gia khong chung minh tong quat sang ban do nha hang moi.
