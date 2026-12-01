# S1 — Tối ưu pipeline ResNet-18

## Baseline `baseline`

ResNet-18 FP32, ảnh 64 × 64, batch train 16, batch inference 16 và `num_workers=0`. Đo cả train một epoch và inference sau warmup trên GPU.

| Chỉ số | Baseline |
|---|---:|
| Train throughput (img/s) | 1.056,19 |
| Thời gian train epoch (s) | 9,468 |
| Loss trung bình 20% step cuối | 1,8456 |
| Inference throughput (img/s) | 2.937,84 |
| Inference p95 (ms/batch) | 3,318 |
| Cold start (s) | 0,0980 |
| Agreement với FP32 (%) | 100,00 |

Profile trên pipeline gốc đo median **2,845 ms/step** để lấy batch và **14,140 ms/step** để chuyển dữ liệu, chạy train step rồi đồng bộ. Chờ dữ liệu chiếm khoảng **16,8%** tổng hai median. Bảng event ghi `aten::convolution_backward` có 184,716 ms self CUDA trên 35 step được profile, đứng đầu các toán tử theo self CUDA time. Các số này gợi ý thử giảm chi phí tính toán khi train trước.

[Benchmark baseline](../../results/s1/bench_baseline.json) · [Profile baseline](../../results/s1/profile_baseline_summary.json) · [Môi trường](../../results/env.json)

## Lượt `train-bf16` — autocast BF16 cho train

### Trước khi sửa

- Mốc đối chiếu là `baseline`.
- Backward convolution chiếm phần lớn self CUDA time trong profile. RTX 4060 Laptop báo hỗ trợ BF16.
- Thử autocast BF16 riêng cho forward và loss khi train CUDA. Giữ model, optimizer, batch và đường inference FP32.
- Dự kiến train nhanh hơn nhờ giảm chi phí convolution. Kiểm tra loss cuối epoch và agreement của inference trên weights của lượt này.

### Sau khi đo

| Chỉ số | `baseline` | `train-bf16` |
|---|---:|---:|
| Train (img/s) | 1.056,19 | 1.118,10 |
| Loss cuối epoch | 1,8456 | 1,8756 |
| Inference (img/s) | 2.937,84 | 3.401,63 |
| Inference p95 (ms/batch) | 3,318 | 2,864 |
| Cold start (s) | 0,0980 | 0,1227 |
| Agreement (%) | 100,00 | 100,00 |

Train nhanh hơn **5,9%**, loss tăng **1,6%** và còn dưới giới hạn tự kiểm 2,1224. Giữ BF16 làm mốc cho lượt kế tiếp. Inference vẫn chạy FP32 cùng batch 16, nên mức tăng throughput inference trong lần này chưa đủ căn cứ để gán cho BF16 train.

[Benchmark `train-bf16`](../../results/s1/bench_train-bf16.json)

## Lượt `infer-b64` — tăng riêng batch inference

### Trước khi sửa

- Mốc đối chiếu là `train-bf16`. Inference đang dùng batch 16, nên 2.000 ảnh phải đi qua 125 vòng lặp có đồng bộ và thu kết quả.
- Thử đổi `INFER_BATCH` từ 16 lên 64, giữ batch train, precision và loader.
- Dự kiến giảm chi phí cố định tính trên một ảnh và tăng img/s. Kiểm tra p95 theo batch và mức khớp FP32.

### Sau khi đo

| Chỉ số | `train-bf16` | `infer-b64` |
|---|---:|---:|
| Train (img/s) | 1.118,10 | 1.073,26 |
| Loss cuối epoch | 1,8756 | 1,8756 |
| Inference (img/s) | 3.401,63 | 4.278,39 |
| Inference p95 (ms/batch) | 2,864 | 6,646 |
| Cold start (s) | 0,1227 | 0,1559 |
| Agreement (%) | 100,00 | 100,00 |

Inference nhanh hơn **25,8%** theo img/s. p95 của batch lớn tăng từ 2,864 lên 6,646 ms. Lượt này xử lý 2.000 ảnh qua 32 batch thay vì 125 batch. Đường train giữ nguyên, loss giống nhau và chênh lệch thời gian train phản ánh dao động giữa lượt. Giữ batch 64 để thử giảm thời gian forward.

[Benchmark `infer-b64`](../../results/s1/bench_infer-b64.json)

## Lượt `infer-fp16` — FP16 cho đường inference CUDA

### Trước khi sửa

- Mốc đối chiếu là `infer-b64`. p95 forward tăng lên 6,646 ms/batch sau khi tăng batch từ 16 lên 64.
- Thử chuyển model inference sang FP16 một lần khi chuẩn bị, sau đó đổi dtype input ngay trên thiết bị cho khớp. Giữ mọi cấu hình train và loader.
- Dự kiến tăng throughput và giảm p95 nhờ giảm chi phí convolution. Kiểm tra agreement với tham chiếu FP32 tối thiểu 98%.

### Sau khi đo

| Chỉ số | `infer-b64` | `infer-fp16` |
|---|---:|---:|
| Train (img/s) | 1.073,26 | 1.093,64 |
| Loss cuối epoch | 1,8756 | 1,8756 |
| Inference (img/s) | 4.278,39 | 5.079,39 |
| Inference p95 (ms/batch) | 6,646 | 4,894 |
| Cold start (s) | 0,1559 | 0,2474 |
| Agreement (%) | 100,00 | 100,00 |

Với cùng batch 64, throughput tăng **18,7%** và p95 giảm **26,4%**. Cold start tăng **0,0915 s** trong lượt này, phù hợp với khả năng có thêm công việc lúc chuẩn bị và chạy batch đầu. Benchmark chưa tách được chi phí chuyển model khỏi các chi phí cold start khác. Giữ FP16 cho inference.

[Benchmark `infer-fp16`](../../results/s1/bench_infer-fp16.json)

## Lượt `numpy-transform` — giảm chi phí chuẩn hóa ảnh trên CPU

### Trước khi sửa

- Mốc đối chiếu là `infer-fp16`. Sau khi giảm thời gian forward, inference đạt 5.079,39 img/s với p95 4,894 ms/batch. Vòng throughput còn bao gồm lấy batch từ loader, copy và thu kết quả. Profile baseline đo median chờ batch 2,845 ms/step.
- Thay riêng bước chuyển ảnh RGB sang CHW float32 và chuẩn hóa bằng NumPy tại `__getitem__`. Giữ resize PIL bilinear, scale 255, mean, std, dtype đầu ra, thứ tự và nhãn ảnh. Tiếp tục thực hiện biến đổi trong lúc lấy ảnh.
- Dự kiến giảm overhead do nhiều thao tác nhỏ mỗi ảnh. Kiểm tra tensor sau biến đổi so với `ToTensor` + `Normalize` và đo lại toàn bộ bench.

### Sau khi đo

| Chỉ số | `infer-fp16` | `numpy-transform` |
|---|---:|---:|
| Train (img/s) | 1.093,64 | 1.274,47 |
| Loss cuối epoch | 1,8756 | 1,8756 |
| Inference (img/s) | 5.079,39 | 8.897,41 |
| Inference p95 (ms/batch) | 4,894 | 3,715 |
| Cold start (s) | 0,2474 | 0,2267 |
| Agreement (%) | 100,00 | 100,00 |

88 mẫu lấy cách đều từ hai split khớp từng phần tử với phép biến đổi starter và giữ đúng nhãn. So với lượt trước, inference img/s tăng **75,2%**, train img/s tăng **16,5%**, loss giữ nguyên. Kết quả phù hợp với việc giảm chi phí chuẩn bị từng ảnh. p95 chỉ đo đoạn forward sau copy nên mức giảm riêng của p95 có thể bao gồm dao động GPU giữa các lượt. Giữ biến đổi NumPy.

Sau khi khôi phục `NUM_WORKERS=0` ở cuối chuỗi thử nghiệm, profile FP32 đo lại thời gian lấy batch ở **1,294 ms/step**, giảm **54,5%** so với 2,845 ms của baseline. Thời gian truyền và tính toán của vòng profile là 15,017 ms/step. Phép profile này giúp kiểm tra phía loader và luôn dùng vòng train FP32 riêng của harness.

[Benchmark `numpy-transform`](../../results/s1/bench_numpy-transform.json) · [Profile `numpy-transform`](../../results/s1/profile_numpy-transform_summary.json)

## Lượt `workers2` — thử hai worker chuẩn bị batch

### Trước khi sửa

- Mốc đối chiếu là `numpy-transform`. Pipeline vẫn chuẩn bị ảnh trong quá trình lấy batch dù bước chuẩn hóa đã rẻ hơn.
- Đổi riêng `NUM_WORKERS` từ 0 lên 2 cho cả hai loader. Các tham số khác dùng cấu hình `numpy-transform`.
- Dự kiến chuẩn bị song song có thể tăng throughput. Windows khởi động worker bằng `spawn`, vì vậy theo dõi cả epoch train, inference img/s và cold start để xem việc khởi động và trao đổi batch có lấn át lợi ích hay không.

### Sau khi đo

| Chỉ số | `numpy-transform` | `workers2` |
|---|---:|---:|
| Train (img/s) | 1.274,47 | 644,79 |
| Loss cuối epoch | 1,8756 | 1,8756 |
| Inference (img/s) | 8.897,41 | 262,16 |
| Inference p95 (ms/batch) | 3,715 | 7,006 |
| Cold start (s) | 0,2267 | 7,1277 |
| Agreement (%) | 100,00 | 100,00 |

**Thay đổi không giúp ích.** Train throughput giảm **49,4%**, inference throughput giảm **97,1%**, cold start tăng khoảng **31,45×**. Trên Windows, mỗi iterator cần khởi động worker bằng `spawn` với cấu hình này. Vòng inference có bấm giờ tạo iterator mới trên cùng loader và `persistent_workers` dùng mặc định `False`. Vì chỉ có 2.000 ảnh, startup và chuyển batch giữa các process có thể lấn át lợi ích chuẩn bị song song. Chênh lệch cold start và throughput ủng hộ cách giải thích này. Harness chưa tách riêng thời gian startup và trao đổi dữ liệu. Bỏ thay đổi và đặt `NUM_WORKERS=0`.

[Benchmark `workers2`](../../results/s1/bench_workers2.json)

## Cấu hình chọn để export

Chọn **`numpy-transform`**, cấu hình có throughput train và inference cao nhất trong các lượt đã đo. Cấu hình gồm train autocast BF16, batch inference 64, model và input inference FP16 trên CUDA, biến đổi NumPy và `NUM_WORKERS=0`.

| Chỉ số | `baseline` | `numpy-transform` | Thay đổi |
|---|---:|---:|---:|
| Train (img/s) | 1.056,19 | 1.274,47 | 1,21× |
| Inference (img/s) | 2.937,84 | 8.897,41 | 3,03× |
| Inference p95 (ms/batch) | 3,318 | 3,715 | +0,397 ms |
| Cold start (s) | 0,0980 | 0,2267 | +0,1286 s |
| Loss cuối epoch | 1,8456 | 1,8756 | +1,6% |
| Agreement (%) | 100,00 | 100,00 | 0 điểm phần trăm |

Throughput tăng với p95 theo batch và cold start cao hơn baseline. Khi dùng số này để sizing S3, `X_gpu_img_s` là throughput đã warmup ở batch 64. `p95_ms` đo `infer_step` sau khi input đã lên GPU. `T_cold_s` gồm dựng và chuẩn bị model từ state đã có trong RAM, lấy batch đầu và chạy inference đầu tiên. SLO triển khai còn phải tính thời gian chờ gom batch, mạng, hàng đợi và khởi động pod.

Lệnh export là `python run.py s1 export --tag numpy-transform`. JSON ghi `source: bench_numpy-transform.json` và `valid: true`.

[Kết quả S1 đã export](../../results/s1.json) · [Benchmark dùng để export](../../results/s1/bench_numpy-transform.json)

## Đối chiếu bằng chứng

| Tag | SHA-256 rút gọn của `pipeline.py` trong benchmark |
|---|---|
| `baseline` | `39106c29a962b173` |
| `train-bf16` | `e287b97913405f19` |
| `infer-b64` | `89df6e0dd4ae2898` |
| `infer-fp16` | `a3c2be5bee814f8e` |
| `numpy-transform` | `55806837aff947c7` |
| `workers2` | `41ccdc0b63149ea1` |

Cả năm lượt thử dùng GPU thật, agreement đều đạt 100% và loss đều dưới giới hạn tự kiểm. Bộ chấm công khai cho phần S1 đạt **25/25 điểm script ước tính**. Ngưỡng GPU vẫn trong giai đoạn hiệu chuẩn và phần TA chấm riêng. Tất cả hash FROZEN khớp. Pipeline hiện tại khớp hash của tag đã export.
