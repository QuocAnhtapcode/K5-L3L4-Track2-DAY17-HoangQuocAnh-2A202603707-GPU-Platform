"""Measure local JPEG-to-classification time on the S1 serving model."""
from __future__ import annotations

import io
import math
import time
from statistics import mean

import numpy as np
import torch
from PIL import Image

from lab.common import DATA, RESULTS, fingerprint, write_json
from lab.s1.pipeline import IMAGE_SIZE, MEAN, STD, build_model, infer_step, prepare_for_inference


def camera_jpegs():
    encoded = []
    with np.load(DATA / "cifar10k.npz") as arrays:
        for pixels in arrays["x_test"][:256]:
            image = Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR)
            with io.BytesIO() as output:
                image.save(output, format="JPEG", quality=85)
                encoded.append(output.getvalue())
    return encoded


def batch_tensor(frames, channel_mean, channel_std):
    tensors = []
    for frame in frames:
        with Image.open(io.BytesIO(frame)) as source:
            image = source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            values = np.asarray(image).transpose(2, 0, 1).astype(np.float32, order="C")
        values /= 255.0
        values -= channel_mean
        values /= channel_std
        tensors.append(values)
    return torch.from_numpy(np.stack(tensors))


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires the CUDA GPU used for S1.")

    device = torch.device("cuda")
    checkpoint = RESULTS / "s1" / "ckpt_numpy-transform.pt"
    model = build_model()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = prepare_for_inference(model, device)
    images = camera_jpegs()
    channel_mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    channel_std = np.asarray(STD, dtype=np.float32)[:, None, None]
    repeats, warm_batches = 3, 8
    results = []
    for size in (1, 8, 16, 64):
        batches = [images[start:start + size] for start in range(0, len(images), size)]
        for index in range(warm_batches):
            x = batch_tensor(batches[index % len(batches)], channel_mean, channel_std)
            infer_step(model, x.to(device)).argmax(dim=1).cpu()
        torch.cuda.synchronize()

        prep_ms, total_ms = [], []
        for _ in range(repeats):
            for frames in batches:
                start = time.perf_counter()
                x = batch_tensor(frames, channel_mean, channel_std)
                prepared = time.perf_counter()
                infer_step(model, x.to(device)).argmax(dim=1).cpu()
                torch.cuda.synchronize()
                prep_ms.append((prepared - start) * 1_000)
                total_ms.append((time.perf_counter() - start) * 1_000)

        sample_count = len(images) * repeats
        results.append({
            "batch": size,
            "timed_batches": len(total_ms),
            "cpu_preprocess_img_s": sample_count * 1_000 / sum(prep_ms),
            "jpeg_to_class_img_s": sample_count * 1_000 / sum(total_ms),
            "jpeg_to_class_p95_ms_per_batch": sorted(total_ms)[math.ceil(0.95 * len(total_ms)) - 1],
        })

    path = write_json(RESULTS / "s3" / "parcel_local.json", {
        "fingerprint": fingerprint(),
        "checkpoint": f"s1/{checkpoint.name}",
        "source": "First 256 CIFAR-10 lab test images, resized to 224×224 and JPEG quality 85",
        "mean_jpeg_bytes": mean(map(len, images)),
        "repeats": repeats,
        "warm_batches_per_size": warm_batches,
        "measurements": results,
    })
    print(path)


if __name__ == "__main__":
    main()
