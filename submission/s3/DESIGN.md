# LogiX-VN Parcel Sort

Đề xuất scale prototype ResNet-18 từ một gateway camera lên 100 gateway. Mức thiết kế là **2.400 ảnh/s ở giờ cao điểm**, **p95 đầu-cuối ≤ 200 ms**, với **5 replica CPU và 3 GPU L4**. Ngoài giờ cao điểm giữ 2 replica mỗi tầng. [Số liệu và cấu hình](design.yaml)

## 1. Ứng dụng và tải

Gateway tại trạm gửi một ảnh JPEG vùng chứa kiện đã cắt từ camera, kèm `depot_id`, `lane_id`, `parcel_id` và `event_id`. Ứng dụng trả lớp, confidence và phiên bản model. Nếu ảnh không đạt hoặc kết quả hết hạn, hệ thống phân loại tại trạm chuyển kiện sang kiểm tay. Hệ thống dùng nhiều ảnh khác nhau của một kiện nếu có, nhưng chỉ áp dụng một quyết định cuối cho kiện và một kết quả cho mỗi `event_id`.

Giả định mỗi gateway có 8 làn. Giờ cao điểm, mỗi làn gửi tối đa 3 ảnh/s từ các khung hình đã chọn, tương đương 24 ảnh/s/gateway. Một gateway thử nghiệm lên 100 gateway tạo tải `100 × 8 × 3 = 2.400 request/s`. Mỗi request có 1 ảnh. Giả định ngày hoạt động có 6 giờ ở 2.400 request/s và 18 giờ ở 400 request/s, tức **900 request/s trung bình**, tỷ lệ peak/average là **2,67×**. Tải là giả định theo số làn và tần suất chọn ảnh. Số liệu vận hành cần được xác nhận bằng đếm ảnh theo từng trạm.

SLO **95% request hợp lệ có kết quả trong 200 ms**, tính từ lúc gateway camera gửi đến khi nhận kết quả. Request hợp lệ bị từ chối, hết hạn hoặc timeout được tính là vi phạm. Ngân sách thiết kế là 70 ms cho mạng tới vùng triển khai và về, 20 ms cho ingress và tiền xử lý, 40 ms chờ queue, 12 ms chờ gom batch, 12 ms cho copy và inference, 16 ms cho ghi và đọc kết quả, và 30 ms dư địa. Đo p95 trực tiếp ở gateway camera trước khi chốt SLO.

## 2. Nút thắt và bằng chứng

| Đường đi | Bằng chứng và quyết định |
|---|---|
| CPU giải mã và chuẩn hóa JPEG | Microbenchmark trên laptop đo khoảng **2.661 ảnh/s riêng ở phía CPU** với batch 8. Chọn mức dự toán **850 request/s** mỗi pod gateway để có chỗ cho xác thực, đọc ảnh, serialize tensor, broker và khác biệt phần cứng. |
| GPU inference theo batch | S1 đạt **8.897,41 ảnh/s** ở batch 64, p95 forward **3,715 ms/batch** và cold start **0,227 s**. Microbenchmark JPEG-to-class ở batch 8 đạt **1.329 ảnh/s**, p95 **9,455 ms/batch**. Dự toán một L4 **1.200 request/s** ở tải tương đương batch 8. |
| Chờ I/O và hàng đợi | W3 ở S2 đạt **7,41×** với async so với tuần tự. Trong mô phỏng S2, p95 thời gian chờ giảm từ **151 s** xuống **1 s** khi đổi từ CPU sang queue. Dùng async cho I/O của gateway và queue cùng tốc độ đến làm tín hiệu scale GPU. |

Microbenchmark chạy ResNet-18 FP16 từ checkpoint S1 trên RTX 4060 Laptop. Đầu vào là 256 ảnh CIFAR-10 chuyển thành JPEG 224×224, lặp ba lần sau warmup. Đo từ lúc bắt đầu giải mã tới khi lấy lớp dự đoán về CPU. Các batch được tạo sẵn. Kết quả chưa bao gồm WAN, broker, gom batch động hay thời gian chạy trên L4. Checkpoint CIFAR là bằng chứng kỹ thuật của prototype. Chất lượng phân loại kiện thực tế cần tập ảnh kiện có nhãn trước khi đưa vào dây chuyền. [S1](../../results/s1.json) · [S2](../../results/s2.json) · [Số đo JPEG-to-class](../../results/s3/parcel_local.json)

| Batch | JPEG-to-class (ảnh/s) | p95 mỗi batch (ms) |
|---:|---:|---:|
| 1 | 316 | 6,035 |
| 8 | 1.329 | 9,455 |
| 16 | 1.624 | 12,391 |
| 64 | 2.377 | 27,879 |

Chạy lại từ root bằng `python -m submission.s3.bench_parcel_path` với dataset và checkpoint `ckpt_numpy-transform.pt` đã tạo ở S1. [Mã microbenchmark](bench_parcel_path.py)

## 3. Sizing và cold start

Mỗi tầng nhận toàn bộ tải hợp lệ, nên `λ_tầng = 2.400 × 1,0`. `X` và `W` là giá trị dự toán cho triển khai. `W` là thời gian trung bình trong tầng ở giờ cao điểm. Giá trị của GPU gồm chờ queue, gom batch và tính toán.

| Tầng | `X` (request/s/replica) | `ρ` | Replica ở peak `ceil(λ / (X × ρ))` | `W` | `L = λW` | Cold start dự toán | Request đến trong cold start `λT` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gateway CPU | 850 | 0,65 | `ceil(2400/552,5) = 5` | 12 ms | 28,8 | 3 s | 7.200 |
| Inference L4 | 1.200 | 0,70 | `ceil(2400/840) = 3` | 30 ms | 72 | 30 s | 72.000 |

Số `λT` là lượng việc đến trong khoảng khởi động. Nếu còn 2 GPU Ready giờ peak, công suất dự toán là 1.680 request/s, thiếu 720 request/s. Trong 30 s có thể tích thêm **21.600 request** nếu tiếp tục nhận mọi việc. Ở gateway, nếu mất một replica giờ peak thì 4 replica còn xử lý 2.210 request/s ở mức mục tiêu. Phần hụt trong 3 s là khoảng **570 request**. Đặt queue giới hạn và prewarm thay vì giữ backlog kéo dài.

Mỗi tầng giữ 2 replica ngoài giờ peak. Mất một replica ngoài giờ peak vẫn còn công suất dự toán 552,5 request/s ở gateway và 840 request/s ở GPU, đủ tải 400 request/s. Cold start 30 s của pod GPU giả định node sẵn sàng và image đã cache. Nếu phải thêm GPU node, dự toán khởi tạo node **120 s** để lên lịch prewarm và đo lại trên GKE. Cold start S1 **0,227 s** cung cấp mốc model local. Pod thực còn có scheduling, tải image, kiểm weights và warmup.

**Nếu tải tăng 25%:** 3.000 request/s cần 6 gateway và 4 GPU theo cùng công thức. Phải nâng giới hạn HPA và chuẩn bị quota cho tổng 4 GPU phục vụ cộng 1 GPU rollout trước khi nhận tải đó. Nếu công suất đo trên L4 xuống dưới khoảng **1.143 request/s** mỗi replica, 3 GPU cũng không còn đủ ở 2.400 request/s với `ρ=0,70`.

## 4. Kiến trúc và autoscaling

```mermaid
flowchart LR
  C["Gateway camera tại trạm"] -->|"JPEG + event_id"| G["Gateway CPU · Deployment"]
  G -->|"Tensor FP16 + deadline"| Q["Broker nội vùng · 96 task / 40 ms"]
  Q -->|"Pull khi model Ready"| I["ResNet-18 · Deployment GPU L4"]
  I --> R["Kho kết quả theo event_id"]
  R --> G
  G -->|"Nhãn hoặc tuyến kiểm tay"| C
  G -->|"Tốc độ đến"| M["Metrics adapter"]
  Q -->|"Độ sâu hàng đợi"| M
  M --> H["GPU HPA · 2–3 replica"]
  H --> I
```

- **Gateway CPU** xác thực client, giới hạn kích thước và chiều ảnh, giải mã rồi chuẩn hóa. I/O với broker dùng async. Decode chạy với pool giới hạn để tránh chặn event loop. Mục tiêu scale CPU là 65%, với 2–5 replica. Theo dõi thêm p95 parse, tỷ lệ ảnh hỏng và số request đang chờ xử lý.
- **Broker** giữ deadline và `event_id` theo request. Dùng kiểm tra quota và enqueue nguyên tử để giới hạn 96 task đang chờ. TTL chờ 40 ms, kết hợp quota theo depot. Payload FP16 `3 × 64 × 64 × 2 = 24.576 byte/ảnh` tạo khoảng **56,25 MiB/s** trên luồng payload tại peak. Cần đo tải I/O của broker, gồm cả sao chép và overhead giao thức. Khi queue đầy hoặc không đủ deadline, gateway trả trạng thái quá tải để trạm chuyển kiện sang kiểm tay.
- **GPU Deployment** pull sau khi model Ready, gom tối đa 64 ảnh hoặc 12 ms kể từ ảnh đầu, tùy điều kiện đến trước. Peak 2.400 request/s chia ba pod cho khoảng 800 request/s/pod, tương đương khoảng 10 ảnh trong 12 ms ở tải đều. Thông số batch 8–16 phù hợp làm mốc kiểm thử. HPA lấy khuyến nghị lớn nhất từ queue depth (32 task/replica) và tốc độ đến (840 request/s/replica), trong dải 2–3. Gateway đo `parcel_arrival_rps` trên request hợp lệ trước khi xét giới hạn queue để các lượt bị từ chối vì quá tải vẫn hiện trong tín hiệu scale. Bật scale-down stabilization 300 giây. CPU của pod inference có thể thấp trong lúc đến giới hạn GPU, broker hoặc batching.
- **Prewarm theo lịch** tăng sàn HPA lên 3 trước ca peak 10 phút, kiểm tra đủ 3 pod Ready rồi mới chuyển quota tải sang mức peak. Hạ sàn về 2 sau peak. Khi burst đến sớm hơn lịch, tín hiệu arrival RPS có thể gọi scale-up. Backpressure và kiểm tay bảo vệ dây chuyền khi pod mới chưa Ready. [HPA external metrics](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)

## 5. GPU và quota

Dùng **GKE Standard, Singapore (`asia-southeast1`)**, node pool `g2-standard-4`, mỗi node có một NVIDIA L4 24 GB. Mỗi inference replica yêu cầu nguyên một L4 dành riêng. Chọn dedicated để tránh biến động latency do nhiều tiến trình tranh GPU và để có số liệu định cỡ rõ theo pod. Giữ 2 GPU tối thiểu, 3 ở peak, thêm khả năng cấp GPU thứ tư cho rolling update. Rải pod qua zone khi có node khả dụng. [G2 và L4](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) · [GPU trên GKE](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/gpus)

Namespace serving có `ResourceQuota` cho 4 GPU. Node pool serving có nhãn và taint dành riêng. Nếu nhiều team dùng cụm, batch jobs dùng một node pool khác do Kueue quản lý. Dự toán quota batch là 2 L4 cho training và 1 L4 cho QA trong `ClusterQueue` riêng theo team và `ResourceFlavor` của pool batch. Không cho batch mượn quota serving để bảo vệ giờ phân loại. Quota GPU của dự án cloud cần đủ cho cả hai pool. [Kubernetes ResourceQuota](https://kubernetes.io/docs/concepts/policy/resource-quotas/) · [Kueue ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)

## 6. Manifest và hợp đồng readiness

- [Deployment](manifests/gpu-deployment.yaml) khai báo GPU, node selector, batch, rolling update và probes.
- [Service](manifests/gpu-service.yaml) cung cấp DNS nội bộ cho observability theo pod. Worker pull từ broker theo sơ đồ.
- [Autoscaling](manifests/gpu-autoscaling.yaml) khai báo HPA với hai external metrics. Adapter tổng hợp chúng theo nhãn `queue=parcel-online`.
- [Availability](manifests/gpu-availability.yaml) khai báo namespace, quota rollout và PDB `maxUnavailable: 1` cho gián đoạn tự nguyện.

Image triển khai phải cung cấp `/startupz` thành công sau khi nạp đúng version weights lên CUDA và warmup qua một batch kiểm tra output. `/readyz` chỉ trả `200` khi warmup đã đạt, worker kết nối broker và đang nhận việc. Các trạng thái đang load, warmup lỗi, mất broker và drain trả `503`. Worker áp dụng cùng điều kiện trước khi pull, vì quyết định readiness của Kubernetes chỉ kiểm soát traffic qua Service. Khi nhận `SIGTERM`, dừng pull và hoàn tất hoặc giao trả các task đang giữ trong thời gian grace. `/livez` theo dõi tiến trình hoạt động. [Kubernetes probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/)

Manifest là artefact thiết kế được kiểm tra cục bộ. Thử trên GKE cần publish worker image và weights, tạo Secret `parcel-broker`, cấu hình external metrics adapter, chuẩn bị node pool và tài khoản chạy worker, rồi chạy kiểm thử Ready, rollout và mất một GPU. Tên registry trong manifest là đường dẫn minh họa cần thay bằng image đã phát hành.

## 7. Khi hệ thống hỏng

| Sự cố | Phát hiện sớm | Phản ứng |
|---|---|---|
| Camera mất nét hoặc ROI lệch sau khi đổi góc | Tỷ lệ ảnh mờ hoặc confidence thấp theo camera vượt 15% trong 2 phút | Đưa ảnh của camera đó sang kiểm tay, cảnh báo kỹ thuật trạm và giữ các làn khác phục vụ. |
| Mất một L4 vào peak | Dưới 3 pod Ready quá 10 s hoặc tuổi task đầu queue vượt 25 ms | Giữ các worker Ready, tạo pod thay thế và hạ quota nhận theo công suất còn lại. Đưa kiện có ảnh hết hạn sang kiểm tay. |
| Retry hoặc redelivery trả hai kết quả cho một ảnh kiện | Số lần ghi trùng `event_id` hoặc kết quả về sau deadline tăng | Upsert theo khóa idempotency, dùng số thứ tự làn khi chốt kiện và chỉ phát quyết định đã chốt một lần. |
| Model mới có weights sai hoặc CUDA warmup lỗi | `startupProbe` lỗi, `model_ready=0` hoặc smoke test sai shape | Giữ phiên bản cũ phục vụ trong rollout và rollback image khi vượt `progressDeadlineSeconds`. |

## 8. Chi phí và phương án rẻ hơn

Dự toán **0,90 USD/giờ/node G2 một L4**, tương đương giá dùng để lập ngân sách GPU-giờ tại Singapore. Đây là giả định làm tròn cho thiết kế. Dùng bảng giá chính thức và chọn đúng vùng trước khi mua. Các số dưới đây chỉ tính phần node GPU. Cần tính thêm gateway CPU, broker, lưu trữ, mạng, phí GKE và GPU surge theo hóa đơn thực tế. [Bảng giá VM accelerator của Google Cloud](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

| Cách vận hành | GPU-giờ/ngày | Chi phí GPU/ngày |
|---|---:|---:|
| Mức tối thiểu 2 GPU cả ngày | 48 | 43,20 USD |
| Mức peak 3 GPU cả ngày | 72 | 64,80 USD |
| Lịch đề xuất 2 GPU nền cộng GPU thứ ba trong 6 giờ peak và 15 phút chuyển ca | 54,25 | 48,825 USD |

Lưu lượng ngày là `(2.400 × 6 + 400 × 18) × 3.600 = 77.760.000 request`. Lịch đề xuất cho **0,00062789 USD/1.000 request** từ phần GPU, giả định phục vụ đủ lưu lượng. Giữ 3 GPU cả ngày cho cùng tải tốn **0,00083333 USD/1.000 request**. Chênh lệch là **15,975 USD/ngày**, khoảng **24,65%**. Khoảng 15 phút gồm 10 phút prewarm và 5 phút dự toán cho hạ quy mô. Nếu node được giải phóng chậm hơn, cộng thời gian còn bị tính phí vào GPU-giờ.

Chọn lịch prewarm vì ca peak giả định tập trung 6 giờ. Nếu thời gian phải giữ GPU thứ ba đạt 24 giờ trong ngày, hai phương án hòa vốn về GPU. Với 15 phút chuyển ca, điều đó xảy ra khi peak kéo dài khoảng **23 giờ 45 phút**. Cái giá của lịch rẻ hơn là giảm dự phòng cho burst ngoài lịch. Có thể giảm GPU-giờ tiếp bằng lọc khung hình lặp ở camera, nhưng để dùng 2 GPU cả giờ peak cần giảm ít nhất **30%** tải từ 2.400 xuống 1.680 request/s. Cần đối chiếu ảnh bị loại với kết quả kiểm tay trước khi áp dụng vì hai khung hình gần nhau có thể chứa hai kiện khác nhau.
