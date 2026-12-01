# Báo cáo Lab 17 — Hoàng Quốc Anh

## 1. Thông tin học viên

| Mục | Thông tin |
|---|---|
| Họ và tên | Hoàng Quốc Anh |
| MSSV | 2A202603707 |
| Lớp | K5-L3L4-Track 2 |
| Email | 26ai.anhhq@vinuni.edu.vn |
| Link repo bài nộp | https://github.com/QuocAnhtapcode/K5-L3L4-Track2-DAY17-HoangQuocAnh-2A202603707-GPU-Platform.git |
| Ngày học Day17 theo lịch lớp | 01/12/2026 |
| Môi trường | Windows 11, Python 3.13.4. S1 chạy CUDA trên RTX 4060 Laptop 8 GB. S2 dùng CPU và TCP loopback trên cùng máy. |
| Nguồn S1 | Benchmark GPU thực trên laptop, `valid: true`. |

[MSSV](../../submission/student.txt) · [Môi trường GPU](../../results/env.json) · [Kiểm tra laptop](../../results/local.json)

## 2. Tóm tắt cách làm

CP1 xác nhận CUDA, `spawn` và local I/O. CP2 dùng profile để chọn từng thay đổi tải dữ liệu, batch và precision của ResNet-18. CP3 đo bốn cách chạy trên ba workload và fit Amdahl cho W1. CP4 sửa shard và so autoscaler CPU với queue trên cùng trace. CP5 dùng số đo đó cùng một phép đo JPEG-to-class để đề xuất mở rộng hệ thống phân loại ảnh kiện hàng từ 1 lên 100 gateway.

Đã hoàn thành các sản phẩm kỹ thuật cục bộ của CP1–CP5.
[Checkpoint](../../CHECKPOINTS.md) · [Checklist nộp bài](../../SUBMISSION.md)

## 3. Kết quả và bằng chứng

### S1 — GPU

Tag `numpy-transform` được export với **8.897,41 ảnh/s inference (3,03×)** và **1.274,47 ảnh/s train (1,21×)** so với baseline. Agreement là 100% với tham chiếu FP32. Cold start của harness là **0,227 s**. Lượt `workers2` cho **262,16 ảnh/s inference** và cold start **7,128 s**, nên cấu hình được chọn giữ 0 worker DataLoader. [Stack](../../submission/s1/STACK.md) · [Phân tích từng lượt](../../submission/s1/OPTIMISE.md) · [Export S1](../../results/s1.json)

Bằng chứng từng lượt gồm [baseline](../../results/s1/bench_baseline.json), [profile baseline](../../results/s1/profile_baseline_summary.json), [train BF16](../../results/s1/bench_train-bf16.json), [inference batch 64](../../results/s1/bench_infer-b64.json), [inference FP16](../../results/s1/bench_infer-fp16.json), [transform NumPy](../../results/s1/bench_numpy-transform.json), [profile NumPy](../../results/s1/profile_numpy-transform_summary.json) và [hai DataLoader worker](../../results/s1/bench_workers2.json).

### S2 — Cụm worker

Dự đoán 8 worker được lưu trước khi đo matrix và giữ cùng hash rút gọn `38adc3b3673b3969`. Matrix đạt **12/12 ô**. W1 đạt 3,78× với processes. Phép đo scaling riêng đạt 3,94× ở 8 process, fit Amdahl được `s ≈ 0,144`. Shard xử lý đúng một lần 6.000 kiện, imbalance 1,03×. Policy queue hạ p95 chờ từ 151 s xuống 1 s trên cùng trace 1.866 request. [Dự đoán](../../submission/s2/predictions.yaml) · [FINDINGS](../../submission/s2/FINDINGS.md) · [Export S2](../../results/s2.json)

Bằng chứng gồm [demo spawn](../../lab/s2/demo_spawn.py), [matrix](../../results/s2/matrix.json), [scaling W1](../../results/s2/scale_w1_processes.json), [shard](../../results/s2/shard.json), [mô phỏng CPU](../../results/s2/autoscale_cpu_sim.json) và [mô phỏng queue](../../results/s2/autoscale_queue_sim.json).

### S3 — Thiết kế scale

Mục tiêu thiết kế là **2.400 request/s**, p95 đầu-cuối **200 ms**, với **5 CPU replica và 3 NVIDIA L4** ở peak. Phép đo bổ sung ở batch 8 cho **1.329 ảnh/s JPEG-to-class** trên laptop. Chi phí node GPU dự toán là **48,825 USD/ngày** theo lịch 2 GPU nền và 1 GPU bổ sung quanh giờ peak. Tám câu hỏi được trình bày theo thứ tự trong DESIGN. [Thiết kế](../../submission/s3/DESIGN.md) · [YAML thiết kế](../../submission/s3/design.yaml) · [Số đo JPEG](../../results/s3/parcel_local.json) · [Mã benchmark](../../submission/s3/bench_parcel_path.py)

Manifest của tầng GPU gồm [Deployment](../../submission/s3/manifests/gpu-deployment.yaml), [Service](../../submission/s3/manifests/gpu-service.yaml), [HPA](../../submission/s3/manifests/gpu-autoscaling.yaml) và [Availability](../../submission/s3/manifests/gpu-availability.yaml).

## 4. Quyết định kỹ thuật

- Chọn tag S1 `numpy-transform` vì đạt throughput cao nhất trong các lượt đo và giữ agreement 100%. p95 theo batch tăng khoảng 0,397 ms và cold start tăng khoảng 0,129 s so với baseline. [So sánh S1](../../submission/s1/OPTIMISE.md)
- Tầng GPU của S3 dùng backlog và tốc độ đến để scale. Trong S2, worker bão hòa chỉ dùng 15% CPU, dưới mục tiêu 60% của policy CPU dù backlog lên tới 1.255 task. [So sánh policy](../../submission/s2/FINDINGS.md)
- Một phép tính cần giải thích khi vấn đáp là số GPU ở peak. Với 2.400 request/s và ngân sách 1.200 × 0,70 = 840 request/s trên mỗi replica, cần `ceil(2400/840) = 3 GPU`. Nếu tải tăng 25% thì cần 4 GPU. Mốc 1.200 request/s là dự toán dựa trên phép đo batch 8 và cần xác nhận trên L4. [Sizing](../../submission/s3/DESIGN.md)

## 5. Khó khăn và cách xử lý

- Trên Windows, worker `spawn` nạp lại module. Chuyển phần mở pool vào entry point và thay lambda bằng hàm cấp module để worker nhận task được. Matrix sau khi sửa đủ 12 ô. [Phân tích CP3](../../submission/s2/FINDINGS.md)
- Hai DataLoader worker ở S1 làm tăng cold start và giảm throughput trên dữ liệu nhỏ. Đã giữ lượt đo đó làm bằng chứng và dùng lại `NUM_WORKERS=0`. [Phân tích S1](../../submission/s1/OPTIMISE.md)
- S3 chưa có phép đo tải trên cụm cloud. Microbenchmark RTX 4060 dùng ảnh lab, còn công suất L4, mạng và thời gian Ready là giả định triển khai cần xác nhận. [Giới hạn đo và manifest](../../submission/s3/DESIGN.md)

## 6. Tự kiểm và giới hạn chấm điểm

`status` đạt **14/14**, `s3 check` đạt **19/19**. `grade` báo **67/67 điểm script công khai** gồm S1 25/25, S2 30/30 và S3 12/12. Các ngưỡng GPU còn tạm thời, và điểm TA, vấn đáp, seed ẩn được chấm riêng. Hash FROZEN khớp. Mục còn thiếu gồm lịch sử commit, thông tin repo cá nhân và xác nhận đã nộp LMS. [Kết quả tự chấm](../../results/score_public.json) · [Rubric](../../RUBRIC.md)

## 7. Tài liệu tham khảo

- Dữ liệu CIFAR-10 và ResNet-18 theo pipeline starter. [Chuẩn bị dữ liệu](../../lab/s1/prepare_data.py) · [Pipeline](../../lab/s1/pipeline.py)
- Kubernetes về vòng đời probe và external metrics. [Probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/) · [HPA](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)
- Google Cloud về node pool L4 và đơn giá tham khảo để lập ngân sách. [GPU trên GKE](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/gpus) · [Bảng giá accelerator](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
