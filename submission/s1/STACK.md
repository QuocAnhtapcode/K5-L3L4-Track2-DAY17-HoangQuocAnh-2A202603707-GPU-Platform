# S1 — Stack GPU trên laptop

Môi trường đo là Windows 11 x64 với Python 3.13.4 trong `.venv`. Các phiên bản bên dưới lấy từ [kiểm tra môi trường](../../results/env.json) và phép kiểm tra đọc phiên bản `torchvision` trong cùng `.venv`.

| Tầng | Thành phần và vai trò |
|---|---|
| Phần cứng | NVIDIA GeForce RTX 4060 Laptop GPU, 8.188 MiB VRAM, compute capability 8.9 (`sm_89`, Ada). GPU thực thi kernel và giữ tensors, weights trong VRAM. |
| Driver | NVIDIA 596.21 trong Windows. Driver giao tiếp với GPU và nạp mã kernel tương thích. |
| Runtime và thư viện | Wheel PyTorch dùng CUDA 12.8. cuDNN 9.19.0 (`91900` qua API PyTorch) cung cấp các phép tính deep learning như convolution. |
| Framework | `torch 2.11.0+cu128` và `torchvision 0.26.0+cu128`. PyTorch quản lý tensors, autograd và điều phối kernel. Torchvision cung cấp ResNet-18. |
| Ứng dụng | Pipeline Lab 17 chuẩn bị ảnh 64 × 64, train ResNet-18 và chạy inference theo batch. |

## Wheel CUDA yêu cầu driver mới hơn driver đang chạy

Nếu driver dưới mức wheel thực sự yêu cầu, PyTorch có thể import được nhưng khởi tạo CUDA thất bại. Dấu hiệu thường gặp là `torch.cuda.is_available()` trả `False` với cảnh báo driver quá cũ, hoặc phép cấp phát tensor CUDA đầu tiên báo lỗi. Đây là vấn đề tương thích giữa driver và runtime CUDA của wheel. Có thể khắc phục bằng driver phù hợp hoặc wheel CUDA tương thích. `nvcc --version` báo Toolkit cài trên máy, còn `torch.version.cuda` báo bản CUDA dùng khi build PyTorch. [NVIDIA CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html)

## Image chỉ có kernel cho `sm_90`

`sm_90` nhắm đến Hopper. Laptop này dùng Ada `sm_89`. Nếu binary chỉ có cubin `sm_90` và không chứa PTX hay cubin tương thích với Ada, kernel sẽ thất bại khi launch, ví dụ lỗi `no kernel image is available for execution on the device`. Cần image cung cấp kernel được build cho `sm_89` hoặc chứa mã phù hợp mà driver có thể nạp hay JIT. [NVIDIA Ada Compatibility Guide](https://docs.nvidia.com/cuda/ada-compatibility-guide/)