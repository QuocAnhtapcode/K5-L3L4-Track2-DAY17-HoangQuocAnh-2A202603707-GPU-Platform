# S2 — Kết quả thí nghiệm

## CP3 · Dự đoán và đo các cách chạy song song

Đo trên Windows 11, Python 3.13.4, máy có 32 CPU logic. Matrix dùng **8 worker** theo `suggested_n_workers` trong [kết quả kiểm tra máy](../../results/local.json).

[Dự đoán ban đầu](predictions.yaml) được lưu lúc **22:33:14 ngày 01/12/2026 (GMT+7)**. Matrix starter hoàn thành lúc **22:36:03** và matrix sau khi sửa hoàn thành lúc **22:37:11**. Hash SHA-256 rút gọn `38adc3b3673b3969` khớp giữa hai lượt đo và file hiện tại.

### Phân tích lỗi starter

- Matrix ban đầu đạt **8/12 ô**. Ba ô `processes` lỗi vì lambda nằm bên trong `run_processes` không pickle được. Ô `w3/async` báo `NotImplementedError`.
- `demo_spawn` tạo pool ở cấp module. Process con dùng `spawn` nạp lại module và lại cố mở pool khi khởi tạo. Kết quả là `BrokenProcessPool`. Sau khi đưa phần mở pool vào `if __name__ == "__main__"`, demo chạy một pool và trả `[0, 1, 4, 9, 16, 25, 36, 49]`.
- Executor process truyền hàm cấp module và tuple đối số tới pool có context `spawn`. `map` trả kết quả theo thứ tự đầu vào. Executor async dùng `asyncio.Semaphore(n)` để hạn chế số công việc chạy cùng lúc và `asyncio.gather` để trả kết quả theo thứ tự đầu vào. Matrix sau khi sửa đạt **12/12 ô**. [Demo spawn](../../lab/s2/demo_spawn.py) · [Mã executor](../../lab/s2/executors.py)

### Matrix · Dự đoán so với số đo

Speed-up là `thời gian sequential / thời gian của mode` cho cùng workload. Mốc sequential lần lượt là **1,674 s** (W1), **1,073 s** (W2) và **6,543 s** (W3). Chênh lệch được tính trên số chưa làm tròn.

| Workload | Mode | Thời gian (s) | Dự đoán (×) | Đo được (×) | Đo − dự đoán (×) |
|---|---|---:|---:|---:|---:|
| W1 · Route cost | threads | 1,805 | 0,95 | 0,93 | −0,02 |
| W1 · Route cost | processes | 0,443 | 3,00 | 3,78 | +0,78 |
| W1 · Route cost | async | 1,807 | 1,00 | 0,93 | −0,07 |
| W2 · Checksum | threads | 0,154 | 5,50 | 6,95 | +1,45 |
| W2 · Checksum | processes | 0,354 | 3,80 | 3,03 | −0,77 |
| W2 · Checksum | async | 1,095 | 1,00 | 0,98 | −0,02 |
| W3 · Remote call | threads | 0,808 | 7,50 | 8,10 | +0,60 |
| W3 · Remote call | processes | 1,092 | 5,00 | 5,99 | +0,99 |
| W3 · Remote call | async | 0,883 | 7,50 | 7,41 | −0,09 |

- **W1:** Threads và async đều gần 0,93×. W1 thực hiện vòng lặp Python thuần, nên các thread bị giới hạn bởi GIL. Đường async của harness gọi phép tính đồng bộ ngay trong coroutine. Processes chạy trong các interpreter riêng và đạt 3,78×, cao hơn dự đoán 3,00×. Với bộ 16 task này, phần việc tính toán đủ lớn để bù chi phí tạo pool và truyền task.
- **W2:** Threads đạt 6,95×, cao hơn dự đoán 5,50×. `hashlib` nhả GIL khi băm các khối 1 MiB, nên các thread thực thi SHA-256 đồng thời trong C. Processes đạt 3,03×, thấp hơn dự đoán 3,80×. Tổng 16 task hoàn thành trong khoảng 0,15 s bằng threads, nên chi phí tạo pool và giao task là một lời giải thích hợp lý cho thời gian 0,35 s của processes. Harness đo cả lượt và chưa tách riêng các chi phí này. Async đạt gần 1× vì phép băm đồng bộ giữ event loop đến khi mỗi task xong.
- **W3:** Threads đạt 8,10× và async đạt 7,41× vì phần lớn thời gian nằm ở chờ phản hồi socket. Giá trị 8,10× dùng thời gian của lượt sequential riêng làm mốc, nên sai khác nhỏ giữa hai lượt, như thời gian chờ và lập lịch, có thể làm tỷ lệ nhỉnh hơn 8×. Processes đạt 5,99×, cao hơn dự đoán 5,00×. Chi phí pool vẫn hiện diện, nhưng 96 lời gọi có đủ thời gian I/O để chồng lấp và che được một phần chi phí đó.

[Số đo matrix gốc](../../results/s2/matrix.json)

### Scaling W1 và hệ số Amdahl

Phép đo riêng dùng `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`. Mốc là **một process**, gồm thời gian tạo pool. Dùng `S(n) = T(1)/T(n)` và hiệu suất `S(n)/n`.

| Số process | Thời gian (s) | Speed-up đo được | Hiệu suất | Speed-up theo Amdahl |
|---:|---:|---:|---:|---:|
| 1 | 1,779 | 1,00× | 100,0% | 1,00× |
| 2 | 1,049 | 1,70× | 84,8% | 1,75× |
| 4 | 0,611 | 2,91× | 72,8% | 2,79× |
| 8 | 0,451 | 3,94× | 49,3% | 3,98× |

Fit `S(n) = 1 / (s + (1 − s)/n)` bằng cách viết `y = T(n)/T(1) − 1/n`, `x = 1 − 1/n`, rồi tính `s = Σ(xy) / Σ(x²)` trên các điểm `n = 2, 4, 8`. Kết quả **`s ≈ 0,144`**, tương ứng **14,4% phần tuần tự hiệu dụng** trong phép đo này. Hệ số hấp thụ cả overhead như tạo pool, pickle, truyền task và lập lịch. Theo mô hình, giới hạn tiệm cận là khoảng `1/s = 6,94×`. Hiệu suất thực đo giảm từ 84,8% ở hai process xuống 49,3% ở tám process, với cùng 16 task. [Số đo scaling gốc](../../results/s2/scale_w1_processes.json)

## CP4 · Chia dữ liệu và autoscale theo hàng đợi

### Shard · 6.000 kiện qua 4 process

Starter chia khóa theo depot, trong khi tần suất các depot lệch nhau. Hàm `hash()` của chuỗi dùng salt theo interpreter, nên các process `spawn` có thể gán cùng một kiện cho các rank khác nhau. Khi mọi worker đọc toàn bộ danh sách và tự lọc theo rank, hai worker có thể cùng nhận một kiện hoặc không worker nào nhận kiện đó.

Dùng toàn bộ mã kiện làm khóa và tính BLAKE2b 64 bit trên biểu diễn UTF-8. Tất cả process thu được cùng một giá trị và dùng `digest % n` để xác định đúng một rank. Mã kiện thay đổi trong từng depot, giúp tách kiện từ depot lớn ra cho nhiều worker.

| Chỉ số | Một lượt chạy starter | Sau khi sửa |
|---|---:|---:|
| Xử lý đúng một lần | 3.315 | **6.000** |
| Kiện trùng | 341 | **0** |
| Kiện mất | 2.344 | **0** |
| Kiện theo rank 0/1/2/3 | 625 / 341 / 3.031 / 341 | 1.525 / 1.447 / 1.481 / 1.547 |
| Imbalance | 2,0207× | **1,0313×** |

Imbalance sau khi sửa là `1.547 / (6.000 / 4) = 1,0313×`, dưới ngưỡng 1,25×. Số của starter là quan sát ở lần chạy này và có thể thay đổi vì hash salt. [Mã shard](../../lab/s2/shard.py) · [Kết quả shard](../../results/s2/shard.json)

### Queue policy · Dự báo backlog khi worker Ready

Controller ra quyết định mỗi 5 giây. Một worker Ready xử lý tối đa 8 task/s trong mô phỏng, tức 40 task trong một chu kỳ. Khi còn backlog, policy ước lượng tốc độ đến bằng công suất Ready trung bình của hai lần quan sát cộng với tốc độ tăng hàng đợi. Policy dùng tốc độ này để dự báo lượng việc còn chờ sau `cold_s` và tính số worker cần cho cả tải đến lẫn giải toả backlog.

Worker đang khởi động không đóng góp công suất ngay. Khi ước lượng dịch vụ trong toàn khoảng cold start, policy tính công suất trung bình của nhóm Starting bằng một nửa công suất Ready vì quan sát chỉ có số worker Starting, chưa có thời điểm Ready của từng worker. Quyết định trả về **tổng** số worker, dùng `ready + starting` làm mốc để các worker đang khởi động được tính vào kế hoạch. Khi hàng đợi trống qua các kỳ quan sát, policy giữ ổn định ít nhất 10 giây, tối đa 15 giây tùy `cold_s`, rồi giảm dần. Có giới hạn 1–16 worker. [Mã queue policy](../../lab/s2/policy.py)

### So sánh mô phỏng CPU và queue

Hai lượt dùng cùng seed **1933**, cold start **0,2266622 s** từ [kết quả S1](../../results/s1.json), và đều xử lý đủ **1.866 request**. p95 trong bảng là thời gian nằm trong hàng đợi trước khi được xử lý. SLO của mô phỏng áp dụng cho thời gian chờ, với ngưỡng 2 giây.

| Chỉ số | CPU | Queue |
|---|---:|---:|
| p95 chờ (s) | 151 | **1** |
| Request chờ quá 2 s | 93,94% | **0,00%** |
| Worker-giây, gồm cả Starting | 235 | 325 |
| Task-giây chờ vượt 2 s | 137.764 | 0 |
| Chi phí mô phỏng (worker-giây tương đương) | 27.787,8 | **325,0** |
| Hàng đợi dài nhất (task) | 1.255 | 74 |
| Số lần đổi quy mô | 0 | 10 |

Policy CPU dùng mục tiêu 60%, trong khi worker I/O-bound của mô phỏng chỉ lên tới 15% CPU ngay cả lúc bão hòa. Tại `t=69 s`, nó vẫn có một worker và 1.255 task đang chờ. Policy queue thấy backlog sớm hơn. Tại `t=40 s` có 69 task chờ, 6 worker Ready và 2 worker đang khởi động. Cả hai worker mới Ready ở `t=41 s`, queue về 0 ở `t=44 s` và bắt đầu giảm từ 8 xuống 6 worker ở `t=55 s`.

Chi phí tính theo `worker_seconds + 0,2 × late_task_seconds`. CPU trả `235 + 0,2 × 137.764 = 27.787,8`, còn queue trả `325 + 0,2 × 0 = 325`. Queue dùng thêm 90 worker-giây nhưng giảm **98,83% tổng chi phí** trên trace này nhờ tránh thời gian chờ vượt SLO.

Bộ tự chấm công khai cho queue policy **8/8 điểm**, với chi phí từ khoảng **0,93× đến 1,23×** mốc tham chiếu ở sáu kịch bản công khai. Kiểm thêm 50 seed khác ở năm mức cold start, từ 0,2267 đến 40 giây, và tất cả lượt replay đều xử lý đủ request. Cold start 40 giây vẫn có thể làm SLO chờ 2 giây bị vượt. Ví dụ, p95 ở các kịch bản công khai 40 giây nằm trong khoảng 29–32 giây. Kết quả tổng của **phần script S2 là 30/30** trong lượt tự kiểm công khai.

[Mô phỏng CPU](../../results/s2/autoscale_cpu_sim.json) · [Mô phỏng queue](../../results/s2/autoscale_queue_sim.json) · [Kết quả S2 đã export](../../results/s2.json)
