# Interpolate model files

This branch only holds model files that the Interpolate app downloads on first use. It is not part of the app source.

| File | Size | SHA-256 | Source weights | License |
|---|---|---|---|---|
| `upscale/realesrgan_x4plus_anime_6b_128.tflite` | 18,005,060 bytes | `f2500185ebd54306c0f986ac3279f1fb5f5feeaffe9630c26dbe038afbb3bf98` | [`RealESRGAN_x4plus_anime_6B.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) (SHA-256 `f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da`) from [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause, see `upscale/LICENSE-Real-ESRGAN.txt` |

The anime 6B model has no official TensorFlow Lite release, so it was converted from the official PyTorch weights with [`litert-torch`](https://github.com/google-ai-edge/litert-torch) using `upscale/convert_anime_6b.py`. The weights are unchanged. Input is `[1, 128, 128, 3]` NHWC RGB in 0..1, output is `[1, 512, 512, 3]` NHWC RGB in 0..1 (clamped). The converted model matches the PyTorch reference to within 2e-6.
