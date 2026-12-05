<div align="center">

# 🎞️ Interpolate

**Turn any video into buttery-smooth 60, 90 or 120 fps — and optionally upscale it 2× or 4× — entirely on your phone, with GPU shaders or AI on the NPU.**

[![Build](https://github.com/mininxd/interpolate-app/actions/workflows/build.yml/badge.svg)](https://github.com/mininxd/interpolate-app/actions/workflows/build.yml)
[![Version](https://img.shields.io/badge/version-1.3-7C4DFF)](https://github.com/mininxd/interpolate-app/releases)
[![minSdk](https://img.shields.io/badge/minSdk-29%20(Android%2010)-3DDC84?logo=android&logoColor=white)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Kotlin](https://img.shields.io/badge/Kotlin-2.4.21-7F52FF?logo=kotlin&logoColor=white)](https://kotlinlang.org)
[![Jetpack Compose](https://img.shields.io/badge/Jetpack%20Compose-Material%203%20Expressive-4285F4?logo=jetpackcompose&logoColor=white)](https://developer.android.com/jetpack/compose)

</div>

## ✨ Features

- **60, 90 or 120 fps output** — pick the target in the app. 24, 25, 30, 50 fps or variable-frame-rate phone recordings are retimed onto a constant frame-rate grid.
- **Eleven interpolation modes to experiment with** — nine GPU shader modes and two AI modes (see [the table below](#-interpolation-modes)). Anything approximate is labelled **Experimental** in the app.
- **AI on the NPU** — RIFE and FILM run through [LiteRT](https://ai.google.dev/edge/litert) (`CompiledModel` API). The app tries the **NPU** first (Qualcomm, MediaTek and Google Tensor runtimes are bundled), then the **GPU**, then the **CPU**, and shows which one is actually running.
- **Optional upscaling (Experimental)** — Off / 2× / 4× after interpolation. Four models to pick from (Real-ESRGAN and RealCUGAN-Pro), downloaded on first use. See [Upscaling](#-upscaling-experimental).
- **Optional GFPGAN face enhancement (Experimental)** — restores the largest detected face in every output frame. One-time 431 MB download, very slow. See [Face enhancement](#-face-enhancement-experimental).
- **Optional video stabilization (Experimental)** — a two-pass camera-shake remover, always combined with interpolation (and optionally upscaling). Four methods, picked from a list like the interpolation modes: **Block Matching (GPU)** and **Optical Flow (AI)** fit a similarity; **Homography (GPU)** fits a perspective; **Mesh Warp (AI)** warps an 8×8 grid from the same SpyNet flow. When a method is selected, Weak / Normal / Strong smoothing is offered on that row. Every frame is warped back onto the smoothed path with a 10% centre crop. See [Video stabilization](#-video-stabilization-experimental).
- **In-app updates** — *Check for updates* in the ⋮ menu reads the latest GitHub release, shows its notes, downloads the APK inside the app, verifies it against the release's `SHA256SUMS.txt` and hands it to the Android installer. Optional automatic check on launch.
- **Tweak and re-run** — after a job finishes, changing any setting (frame rate, mode, quality, codec, upscale, stabilize or smoothing) clears the result card and brings back the *Interpolate to N fps* button for the same video. The saved file stays in `Movies/Interpolate`.
- **Hardware all the way** — `MediaCodec` decode → OpenGL ES 2.0 shaders → `MediaCodec` encode. No FFmpeg.
- **H.264 or HEVC** output (HEVC is offered only when your device has an encoder for it).
- **Original audio kept** — the audio track is copied bit-for-bit (passthrough), interleaved with the new video.
- **Runs in the background** — a WorkManager foreground job with a progress notification and a cancel action; you can leave the app.
- **Saved to `Movies/Interpolate`** via MediaStore, then open or share it straight from the app.
- **Pick from the Photo Picker or any file provider** (SAF), or share a video *to* Interpolate from another app.
- **Material 3 Expressive UI** — `MaterialExpressiveTheme`, expressive motion scheme, `LargeFlexibleTopAppBar`, `ContainedLoadingIndicator`, `LinearWavyProgressIndicator`, connected `ToggleButton` groups, shape-morphing buttons and `MaterialShapes`. Dynamic color on Android 12+, light & dark themes, themed (monochrome) adaptive icon.
- English-only UI (the app is locked to the `en` locale).

## 🎛️ Interpolation modes

| # | Mode | Family | How it works | Speed | Status |
|---|---|---|---|---|---|
| 1 | **Frame Duplication** (Nearest-Neighbor) | GPU shaders | Repeats the nearest original frame. No new images, just a constant output frame rate. | ⚡⚡⚡⚡ | Stable |
| 2 | **Frame Blending** (Linear / Cross-Dissolve) | GPU shaders | Cross-fades neighbouring frames. | ⚡⚡⚡⚡ | Stable |
| 3 | **Block Matching** (MEMC / EPZS) *(default, Recommended)* | GPU shaders | Block search on a 1/8 luma copy, motion-compensated warp, cross-fade fallback at occlusions. **High quality** option: EPZS-style candidate refinement at 1/4 size in **both** directions, each pixel picks the direction whose warp agrees best (Experimental). | ⚡⚡⚡ / ⚡⚡ | Stable / Experimental |
| 4 | **Motion-Adaptive Interpolation** | GPU shaders | Simplified motion-adaptive method: per pixel, the local frame difference and the block-matching vector magnitude pick the recipe — cross-fade where nothing moves, motion-compensated blend where the warp agrees, the nearer warped frame where it does not. Less ghosting than plain blending on fast motion. | ⚡⚡⚡ | Experimental |
| 5 | **Block Matching with OBMC** (Overlapped Block Motion Compensation) | GPU shaders | Simplified OBMC: the Block Matching motion field, composited by warping with the four neighbouring block-centre vectors and blending them with raised-cosine window weights based on the pixel's position inside its block. Reduces blocking artefacts of the plain per-pixel warp. | ⚡⚡⚡ | Experimental |
| 6 | **Motion-Compensated Median** | GPU shaders | Simplified: three candidates per pixel — forward warp, backward warp, plain cross-fade — combined by a per-channel median, which discards a one-sided warp outlier (occlusion) instead of averaging it in. | ⚡⚡⚡ | Experimental |
| 7 | **Classical Optical Flow** (Farneback / Lucas-Kanade / TV-L1) | GPU shaders | Dense sub-pixel pyramidal Lucas-Kanade (4 levels, 3 iterations each), vectors packed 16 bits per component into RGBA8. Farneback and TV-L1 are not implemented. | ⚡⚡ | Experimental |
| 8 | **Phase-Based Interpolation** | GPU shaders | Simplified: a 4-level Riesz pyramid of the luma at half size; each band's local phase difference is scaled by the output time and its amplitude cross-faded. Colour and the finest detail are cross-faded. Best on small, smooth motion; rings on large motion. | ⚡⚡ | Experimental |
| 9 | **Deep Optical Flow / Splatting** (DAIN / Softmax Splatting) | GPU shaders | Softmax splatting **without a network**: Lucas-Kanade flow in both directions, each frame forward-splatted to the output time with weights `exp(−24·z)` where `z` is the brightness-constancy error, normalised, holes filled with a cross-fade. Not the DAIN network and not a deep flow model. | ⚡⚡ | Experimental |
| 10 | **Intermediate Flow Estimation** (IFNet / RIFE) | AI | [RIFE 4.25 Lite](https://github.com/hzwer/Practical-RIFE). **Fast** option: once per frame pair at the halfway point, other in-between frames fade toward it (90/120 fps only partly AI). **Quality** option: applied recursively on a 1/8 time grid, up to 7 runs per pair. | 🐢 / 🐢🐢 | Experimental |
| 11 | **Diffusion / Transformer-Based Synthesis** (FILM / EMA-VFI) | AI | [FILM](https://github.com/google-research/frame-interpolation) once per output frame at the exact time. Neither a diffusion model nor EMA-VFI is included. Usually falls back to the CPU and needs about 3 GB of free memory (the app checks before starting). | 🐢🐢🐢 | Experimental |

Measured on a 1280×720 synthetic test clip (30 → 60 fps on the emulator, PSNR of the synthesized frames against ground truth; the H.264 ceiling for untouched frames is about 29.7 dB): Block Matching High quality 28.8 dB, RIFE 28.5 dB, Block Matching 28.2 dB, Splatting 27.3 dB, Optical Flow 26.2 dB, Frame Blending 24.9 dB, Phase-Based 24.6 dB, Frame Duplication 22.3 dB.

**About the AI modes**

- The networks work at a fixed size (RIFE 768×640, FILM 512×512). Interpolate feeds them a downscaled copy of each frame, upscales the result on the GPU and adds full-resolution detail back from the Block Matching warp (`detail = warp − lowpass(warp)`, only where the warp is reliable). That is why they are labelled Experimental.
- Models are **not** bundled. The first time you start an AI mode, the app downloads the model once (RIFE ≈ 29 MB, FILM ≈ 71 MB), checks its SHA-256 and keeps it in private app storage. The network is used only for these model downloads and for the optional update check (see [Updates](#-updates)).
- Accelerator order: **NPU → GPU → GPU + CPU → CPU**. Each candidate must pass a test inference before it is used, and the one that wins is shown while processing, on the result card, and next to the mode ("Last run on this device").
- Expect seconds per frame pair, not milliseconds. Short clips are the best way to try them.

| Model | File | Size | License | Source |
|---|---|---|---|---|
| RIFE 4.25 Lite | `rife-4.25-lite-576p.tflite` | 28.5 MB | MIT | [Hawkynt/mediadroid-models](https://huggingface.co/Hawkynt/mediadroid-models) |
| FILM | `model_512_quant_float16.tflite` | 70.6 MB | Apache-2.0 | [egemenertugrul/frame-interpolation-tflite-unity](https://github.com/egemenertugrul/frame-interpolation-tflite-unity) |

## 🔍 Upscaling (Experimental)

An optional **Upscale** section sits below the interpolation modes: **Off**, **2×** or **4×**. When it is on, every output frame (after interpolation) goes through a super-resolution network ([Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) or Real-CUGAN):

1. The finished frame is composed at source size into an offscreen buffer and read back once.
2. It is cut into tiles with a 12 px overlap (clamped at the edges) — 128×128 tiles for the Real-ESRGAN models, 256×256 for RealCUGAN-Pro — and each tile runs through the network on the **NPU → GPU → GPU + CPU → CPU** (the same LiteRT fallback as the AI modes; the accelerator in use is shown while processing and on the result).
3. Each result tile (512×512 for the 4× models) is uploaded to a mipmapped texture and only its centre is drawn into the matching rectangle of the encoder surface, so memory stays at one source-size frame plus one tile, at any output size.

Tile size and native scale are per-model properties. The Real-ESRGAN models are 4× networks; **2×** runs the 4× model and filters the result down. RealCUGAN-Pro is a native 2× network: **2×** is a single pass, and **4×** runs the network twice at framebuffer level (the full 2× frame is produced offscreen, then tiled through the network again).

| Model | Size | Speed | Source | License |
|---|---|---|---|---|
| `realesr-general-x4v3` *(default)* | 3.5 MB | fastest | [litert-community/real-esrgan-x4v3-litert](https://huggingface.co/litert-community/real-esrgan-x4v3-litert) (official LiteRT export, pinned commit) | BSD-3-Clause |
| `RealESRGAN_x4plus` | 67 MB (62 MB zip download) | ~10× slower | [Qualcomm AI Hub Models](https://huggingface.co/qualcomm/Real-ESRGAN-x4plus) TFLite float asset, v0.67.0 | BSD-3-Clause |
| `RealESRGAN_x4plus_anime_6B` | 18 MB | ~3–4× slower | Converted for LiteRT from the [official weights](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4) with `litert-torch`; hosted on this repo's [`models` branch](https://github.com/mininxd/interpolate-app/tree/models) with the conversion script | BSD-3-Clause |
| `RealCUGAN-Pro x2 conservative` | 2.6 MB (15.6 MB zip download) | native 2×; 4× runs it twice | [MihonLift models-v1 LiteRT pack](https://github.com/AlexZorzi/MihonLift/releases/tag/models-v1) (`realcugan-pro-x2-conservative.tflite`, extracted from the pack zip) | MIT |

Every model is downloaded once, on first use, and checked against a pinned SHA-256 (zip packs are verified, extracted and verified again).

## 🪞 Face enhancement (Experimental)

An optional **Face Enhance** toggle sits below the Upscale section. When it is on, every output frame (after interpolation, before upscaling) is read back and its largest detected face is restored with [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN) and blended back in:

1. Faces are found with the bundled ML Kit face detector (fully offline; the platform `android.media.FaceDetector` cannot be used — its `midPoint()` API is gone from the SDK 37 stubs); only the **largest** face is used, framed from its eye landmarks.
2. A square crop is built from the face's eye midpoint and eye distance (side ≈ 3.2 × eye distance, eyes above the crop centre — a simplified eye-based alignment, **not** the landmark similarity warp GFPGAN is usually run with), resized to 512×512 and normalised to [-1, 1] NCHW.
3. GFPGAN runs through LiteRT with the usual **NPU → GPU → GPU + CPU → CPU** fallback; the result is resized back and pasted in with a feathered elliptical mask.

The model is the fp16 LiteRT export from [litert-community/GFPGAN-v1.4-LiteRT](https://huggingface.co/litert-community/GFPGAN-v1.4-LiteRT) (Apache-2.0), downloaded once on first use and checked against a pinned SHA-256. **It is 431 MB, needs roughly 1.2 GB of free memory (the app checks before starting), and takes seconds per frame without a supported NPU** — a whole video at 60 fps means one restoration per output frame. Only frontal faces are detected; frames without one pass through unchanged. Start with a few seconds of video.

**It is slow.** On the Android emulator's CPU, `realesr-general-x4v3` takes about 0.7 s per tile, so a 320×180 clip needs about 5 s per frame and a 720p frame roughly a minute. A supported NPU is far faster. Start with a few seconds of video. The encoder also limits the output size, and the limit is lower at high frame rates: the app shows the final size before you start and explains when the encoder caps it (a lower frame rate allows a bigger size).

## 🎥 Video stabilization (Experimental)

An optional **Stabilize** section sits below Face Enhance. Methods are picked from a list in the same style as the interpolation modes: **Off**, **Block Matching (GPU)**, **Homography (GPU)**, **Optical Flow (AI)** and **Mesh Warp (AI)**. Choosing a method other than Off reveals **Weak** / **Normal** / **Strong** smoothing on that row (**Weak** ~0.5 s, **Normal** ~1 s, **Strong** ~2 s), the same way Block Matching reveals its extra options. Stabilization is a **two-pass** process:

1. **Analysis pass.** The video is decoded a second time, before the encoder is even set up, and motion between consecutive frames is estimated from a motion field. Increments are **composed** into a trajectory (similarities about the frame centre, or a homography / mesh), which is smoothed with a centred Gaussian. The window length is the smoothing setting. At the clip ends the slope is a least-squares fit over one window of samples, so a steady pan stays a ramp and a shake is not mistaken for one.
2. **Warp pass.** The normal pipeline then runs unchanged, except that each decoded frame is first warped by its correction — the difference between the smoothed and the original trajectory — as it is ingested. Rotation is applied in **pixel** space (so a 16:9 frame is not sheared). The output samples the source with a zoom of about 1/0.9 plus the correction, so the visible frame is the centre 90% of the source and the warped edges never show. If a correction would sample outside the frame, it is shrunk until the corners fit, or falls back to the crop alone.

The methods differ in how the motion field is measured and how it is fitted:

- **Block Matching (GPU)** reuses the interpolation Block Matching machinery at 1/8 resolution (luma downscale, ±5-texel search, reliability-weighted smoothing), then fits a robust similarity (median gate, least squares, one outlier-rejection round). No download, no extra memory.
- **Homography (GPU)** uses the same GPU motion field, fitted as a robust homography (RANSAC + normalized DLT) so a slight plane / perspective change can be followed. The four frame-corner paths are smoothed and a perspective warp is applied in the fragment shader.
- **Optical Flow (AI)** runs a [SpyNet](https://github.com/sniklaus/pytorch-spynet) optical-flow network at 320×256 through LiteRT with the usual **NPU → GPU → GPU + CPU → CPU** fallback, and samples the dense flow field for the same similarity fit as **Block Matching (GPU)**. The model is downloaded once on first use and checked against a pinned SHA-256; its exact file is pinned in `ai/StabModel.kt`. SpyNet weights are research weights; see the license note there.
- **Mesh Warp (AI)** uses the same SpyNet flow, kept as an 8×8 mesh (median of nearby samples at each node) instead of one global similarity, which can follow motion that is not the same across the frame (parallax). The mesh is uploaded as a small texture and the frame is warped in the fragment shader. No extra model download.

Stabilization always runs together with interpolation to 60, 90 or 120 fps, and can be combined with upscaling and face enhancement. Audio, timestamps and resolution behaviour are unchanged. The analysis pass decodes the whole video once extra, so stabilized jobs take noticeably longer, and the 10% crop is always applied while stabilization is on. A large moving subject can still bias a global fit (**Block Matching (GPU)**, **Homography (GPU)**, **Optical Flow (AI)**); **Mesh Warp (AI)** is more tolerant of parallax but can still be pulled by a dominant moving object.

## 🔄 Updates

**⋮ → Check for updates** queries `https://api.github.com/repos/mininxd/interpolate-app/releases/latest` and compares the release tag with the installed version. When a newer release exists, the app shows its notes and, on request, downloads the APK into its cache with a progress bar, verifies it against the release's `SHA256SUMS.txt` (a release without it, or a mismatching file, is rejected) and starts an Android `PackageInstaller` session. Android asks you to confirm; the first time it also asks you to allow *Install unknown apps* for Interpolate. No browser is involved. **⋮ → Check for updates automatically** (on by default) does a quiet check at most once a day on launch and only speaks up when there is an update.

## 📸 Screenshots

Real captures from Interpolate running on an Android 15 emulator (light theme, no dynamic color wallpaper). The emulator has no NPU and no OpenCL GPU, so the AI mode falls back to the CPU there.

| Pick | Selected | GPU shader modes | AI modes |
|:---:|:---:|:---:|:---:|
| <img src="docs/screenshots/home.png" width="200" alt="Pick a video"> | <img src="docs/screenshots/selected.png" width="200" alt="Video selected"> | <img src="docs/screenshots/modes-gpu.png" width="200" alt="GPU shader modes"> | <img src="docs/screenshots/modes-ai.png" width="200" alt="AI modes"> |

| AI running | AI result |
|:---:|:---:|
| <img src="docs/screenshots/ai-progress.png" width="200" alt="AI mode running, showing the accelerator"> | <img src="docs/screenshots/ai-done.png" width="200" alt="Result card with the mode and accelerator used"> |

## 🧠 How it works

### App architecture

```mermaid
flowchart TB
    UI[Compose UI<br/>HomeScreen] <--> VM[MainViewModel<br/>UiState · prefs]
    VM -->|enqueue| W[InterpolateWorker<br/>WorkManager foreground job]
    W --> VI[VideoInterpolator<br/>decode → GL → encode → mux]
    VI --> FR[FrameRenderer + Shaders<br/>shader modes]
    VI --> AI[AiInterpolator<br/>RIFE / FILM on LiteRT]
    VI --> UP[Upscaler + AiUpscaler<br/>SR tiles on LiteRT]
    VI --> FE[FaceEnhancer + AiFaceEnhancer<br/>GFPGAN largest face on LiteRT]
    VI --> ST[StabilizationAnalyzer<br/>pass 1: camera path → per-frame warps]
    ST --> AF[AiFlowEstimator<br/>SpyNet flow on LiteRT, AI method only]
    AI --> MS[ModelStore<br/>download + SHA-256]
    UP --> MS
    FE --> MS
    AF --> MS
    VI --> OS[OutputStore<br/>MediaStore Movies/Interpolate]
    W -->|progress / result| VM
    VM --> UPD[Updater<br/>GitHub Releases → verified APK → PackageInstaller]
    UPD --> IR[InstallReceiver]
```

### Video pipeline

```mermaid
flowchart LR
    A[Video file<br/>Photo Picker / SAF / share] --> B[MediaExtractor]
    B -->|video samples| C[MediaCodec decoder<br/>hardware]
    B -->|audio samples| M
    C -->|Surface| D[SurfaceTexture<br/>OES texture]
    D -->|stabilize on| WP[Warp by correction<br/>similarity / homography / mesh<br/>+ centre 90% crop]
    WP --> E
    D --> E[RGBA frame ring<br/>prev / next + PTS]
    E --> F[Motion / flow / phase passes<br/>or AI network on LiteRT]
    F --> I[Composite shader<br/>frame at time t]
    I --> FE[FaceEnhancer<br/>GFPGAN, largest face only<br/>only when Face Enhance is on]
    FE -->|Upscale Off| J
    FE -->|Upscale 2× / 4×| U[Upscaler<br/>per-model tiles → SR network<br/>NPU / GPU / CPU]
    U --> J[MediaCodec encoder<br/>H.264 / HEVC<br/>eglPresentationTimeANDROID]
    J --> M[MediaMuxer MP4]
    M --> N[MediaStore<br/>Movies/Interpolate]
```

The steps below describe the default Block Matching mode; the other modes replace step 4 and 5.

1. **Decode to the GPU.** The hardware decoder renders straight into a `SurfaceTexture`, so frames never touch the CPU.
2. **Keep two frames.** Each decoded frame is copied into a two-slot RGBA ring (`prev`, `next`) together with its presentation timestamp (PTS).
3. **Constant output clock.** Output timestamps are `t₀ + k / targetFps`. For every output time between `prev.pts` and `next.pts`, the phase `α = (t − prev) / (next − prev)` is computed from the *real* PTS values, so variable-frame-rate input comes out smooth and constant-rate.
4. **Lightweight motion estimation** (Block Matching, once per source frame pair): both frames are reduced to 1/8-resolution luma, then a fragment shader does an exhaustive ±5-texel search (≈ ±40 px at full resolution) with a 5-tap SAD and a small bias towards short vectors. A second pass smooths the vector field, weighting reliable vectors more.
5. **Synthesis.** The composite shader samples `prev` at `p + α·d` and `next` at `p − (1−α)·d`, blends them by `α`, and where the two warped samples disagree it smoothly falls back to a plain cross-fade, which hides artefacts at occlusions and scene cuts.
6. **Encode & mux.** The result is drawn into the encoder's input surface with `eglPresentationTimeANDROID`; the hardware encoder produces H.264/HEVC at the chosen frame rate, and `MediaMuxer` interleaves it with the untouched original audio. The finished MP4 is published to `Movies/Interpolate`.

The shader modes use only OpenGL ES 2.0 and stock Android media APIs, so they are light on memory and battery and work on practically every Android 10+ device.

**Block Matching → High quality** adds a 1/4-resolution refinement around the coarse vectors (candidates from the pixel and its four neighbours, then a ±2 search), runs the whole search a second time with the frames swapped to get backward vectors, and blends the two warps per pixel by how well each one matches. **Classical Optical Flow** builds a 4-level luma pyramid and runs Lucas-Kanade with a 5×5 window coarse-to-fine. **Splatting** runs that flow in both directions, computes a per-pixel brightness-constancy error for each direction, and gathers the forward-splatted contributions of a 5×5 neighbourhood weighted by bilinear footprint × `exp(−24·z)`. **Phase-Based** builds Gaussian and Riesz pyramids (4 band levels at half resolution) at ingest, shifts each band's phase toward the output time where the phase difference is unambiguous, collapses the pyramid and adds the luma correction onto the cross-faded colour.

When **Upscale** is on, the composited frame is drawn into an offscreen buffer instead of the encoder surface, then tiled through the selected super-resolution network and drawn into the encoder surface at 2× or 4× (see [Upscaling](#-upscaling-experimental)). When **Face Enhance** is on, the composited frame first goes through the GFPGAN pass (see [Face enhancement](#-face-enhancement-experimental)) and only then to the upscaler or the encoder.

When **Stabilize** is on, an analysis pass runs before all of this (see [Video stabilization](#-video-stabilization-experimental)): the input is decoded again on a private EGL context, the camera trajectory is estimated and smoothed, and each frame of the main pass is warped by its correction matrix as it is copied into the frame ring — so interpolation, face enhancement and upscaling all see already-stabilized frames.

**AI modes** add one step: each decoded frame is also box-filtered to the network size and read back once (`glReadPixels`). LiteRT runs on its own thread so its GPU or NPU work never disturbs the encoder's EGL context. The network output is uploaded as a texture and composited at full resolution with the Block Matching detail layer.

## 📥 Download

- **Releases:** grab the APK from the [Releases page](https://github.com/mininxd/interpolate-app/releases) (published automatically for every `v*` tag).
- **Latest build:** open the [Actions tab](https://github.com/mininxd/interpolate-app/actions/workflows/build.yml), pick the newest green run and download the **`Interpolate-v1.3-release`** artifact (a zip containing the APK and its SHA-256).

Install the APK on your device (allow installs from your browser/file manager when asked). After that, the app can update itself from **⋮ → Check for updates**.

### Permissions

| Permission | Why |
|---|---|
| `INTERNET` | Downloading the optional AI models (interpolation and upscaling) on first use, and checking GitHub Releases for updates. Nothing else is sent anywhere. |
| `REQUEST_INSTALL_PACKAGES` | Installing a downloaded, checksum-verified update. Android still asks you to allow *Install unknown apps* and to confirm each install. |
| `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_DATA_SYNC`, `FOREGROUND_SERVICE_MEDIA_PROCESSING` | Keeping the processing job alive in the background. |
| `POST_NOTIFICATIONS` | The progress notification with its cancel action. |
| `WAKE_LOCK` | Used by WorkManager so a long job is not stopped while the screen is off. |

Videos are opened through the Photo Picker / Storage Access Framework, so no storage or media permission is requested.

### Requirements

| | |
|---|---|
| Android | 10 (API 29) or newer |
| GPU | OpenGL ES 2.0 |
| AI modes and upscaling | Optional. NPU used on supported Qualcomm, MediaTek and Google Tensor chips; otherwise GPU or CPU. One-time model download. |
| Target SDK | 36 · compiled against SDK 37.2 |

## 🛠️ Build from source

```bash
git clone https://github.com/mininxd/interpolate-app.git
cd interpolate-app
# JDK 17 and the Android SDK are required (ANDROID_HOME or local.properties: sdk.dir=...)
./gradlew assembleRelease
# -> app/build/outputs/apk/release/Interpolate-v1.3-release.apk
```

Debug build (installs side by side with the release as `io.github.mininxd.interpolate.debug`):

```bash
./gradlew installDebug
```

CI does exactly the same in [`.github/workflows/build.yml`](.github/workflows/build.yml): JDK 17 + Gradle wrapper → `assembleRelease` → artifact upload, plus a GitHub Release when a `v*` tag is pushed:

```bash
git tag v1.3 && git push origin v1.3
```

## 🧰 Tech stack

| Area | Library / API | Version |
|---|---|---|
| Language | Kotlin (AGP built-in Kotlin) | 2.4.21 |
| Build | Android Gradle Plugin · Gradle | 9.5.3 · 9.9.3 |
| UI | Jetpack Compose BOM | 2026.11.01 |
| Components | Material 3 (Expressive APIs) | 1.5.0 |
| Background work | WorkManager | 2.12.0 |
| Activity / Lifecycle | activity-compose · lifecycle | 1.13.0 · 2.11.1 |
| Media | MediaExtractor, MediaCodec, MediaMuxer, MediaStore | platform |
| Rendering | EGL14 + OpenGL ES 2.0 (GLSL ES 1.00) | platform |
| On-device AI | LiteRT (`litert`, `litert-gpu`, NPU runtimes for Qualcomm, MediaTek, Google Tensor) | 2.4.1 |
| Face detection | ML Kit Face Detection (bundled model, offline) | 16.1.7 |

## 📁 Project layout

```
app/src/main/java/io/github/mininxd/interpolate/
├── MainActivity.kt            # entry point, share-target handling
├── InterpolateApp.kt          # notification channel
├── engine/
│   ├── InterpolationMode.kt   # the eleven modes, their family and Experimental flag
│   ├── VideoInterpolator.kt   # decode → GL → encode → mux pipeline, retiming, AI driver
│   ├── FrameRenderer.kt       # GL passes per mode: motion search, HQ refine, optical flow, phase pyramid, softmax splatting, adaptive/OBMC/median composites, AI composite
│   ├── Shaders.kt             # GLSL ES 1.00 shaders
│   ├── Upscaler.kt            # tile-based super-resolution pass into the encoder surface (per-model tile/scale, two-pass when the requested factor exceeds the model's native scale)
│   ├── FaceEnhancer.kt        # GFPGAN pass: ML Kit largest face, eye-landmark crop, restore, feathered paste-back
│   ├── Stabilizer.kt          # stabilization analysis pass (GPU block matching or SpyNet flow) and per-frame warp selection
│   ├── StabilizationMath.kt   # similarity / homography / mesh fits, path composition, Gaussian smoothing, sampling warps (no Android deps)
│   ├── ai/AiModel.kt          # interpolation model URLs, SHA-256, input sizes, licenses
│   ├── ai/UpscaleModel.kt     # super-resolution models (per-model tile/scale) and the Off / 2× / 4× factor
│   ├── ai/FaceModel.kt        # face restoration model (GFPGAN) URL, SHA-256, license
│   ├── ai/StabModel.kt        # stabilization flow model (SpyNet) URL, SHA-256, license
│   ├── ai/ModelStore.kt       # one-time download + checksum (zip assets too)
│   ├── ai/AiInterpolator.kt   # LiteRT CompiledModel with NPU → GPU → CPU fallback
│   ├── ai/AiUpscaler.kt       # same fallback for the upscaling tile network
│   ├── ai/AiFaceEnhancer.kt   # same fallback for the face restoration network
│   ├── ai/AiFlowEstimator.kt  # same fallback for the SpyNet flow network (two inputs, one flow field)
│   ├── EglCore.kt / GlUtil.kt # EGL + GL helpers
│   ├── VideoProbe.kt          # metadata & thumbnail
│   └── OutputStore.kt         # MediaStore publishing (Movies/Interpolate)
├── update/
│   ├── Updater.kt             # GitHub Releases check, version compare, download + SHA256SUMS.txt check, PackageInstaller session
│   └── InstallReceiver.kt     # install status (user confirmation, success, failure)
├── work/InterpolateWorker.kt  # foreground WorkManager job + notification
└── ui/                        # Compose screens, ViewModel, Material 3 Expressive theme
```

## 🐞 Issues and requests

[Open an issue](https://github.com/mininxd/interpolate-app/issues/new/choose) with one of the forms (blank issues are disabled):

- **Bug report** — device model, Android version, app version, interpolation mode, target frame rate, steps to reproduce, expected and actual behavior, logs or screenshots.
- **Feature request** — what you would like, a proposed solution, alternatives you considered.
- **AI model request** — model name, repository or paper, license, weights, and why this model.

## ⚠️ Known limitations

- The shader modes are fast classic methods: very fast motion (> ~40 px per source frame), thin repeating patterns or heavy motion blur can produce soft or ghosted in-between frames. Optical flow can wobble on repeating textures, and the simplified phase-based mode rings around large motion.
- The AI modes are slow on phones without a supported NPU, and they see a downscaled frame (see above). NPU support depends on the chip vendor's drivers; when the NPU cannot compile the model the app falls back to the GPU or CPU on its own.
- The APK is larger than a shader-only app (about 17 MB) because it ships LiteRT and the NPU runtimes; the AI models themselves are downloaded only when used.
- Upscaling is very slow without a supported NPU (seconds to minutes per frame) and heats the phone; running it together with an AI interpolation mode needs memory for both models (the app checks before starting). The emulator has no usable GPU for these models, so they run on its CPU there.
- Face enhancement is even slower (one 431 MB GFPGAN restoration per output frame), detects faces with ML Kit, enhances only the largest face, and uses a simplified eye-landmark crop instead of a full landmark similarity warp, so quality varies and profile or partly hidden faces are skipped.
- Stabilization decodes the whole video a second time for its analysis pass and always crops to the centre 90% while it is on. **Block Matching (GPU)**, **Homography (GPU)** and **Optical Flow (AI)** fit a single global motion per frame pair, so a large moving subject can bias the fit; **Mesh Warp (AI)** follows an 8×8 field and handles parallax better, but a dominant moving object can still pull individual nodes. Rolling-shutter wobble within a frame is not corrected. The path smoother is a Gaussian, not an L1 / constant-velocity path, so very slow residual drift can remain. The AI methods are experimental and depend on the converted SpyNet model pinned in `StabModel.kt`.
- HDR / 10-bit sources are processed through an 8-bit RGBA path (output is SDR).
- Audio is copied only if its codec is supported by the MP4 muxer (AAC, AMR, Opus…); otherwise the video is saved without audio and the app tells you.
- The output always keeps the source resolution (times the upscale factor). When no encoder can sustain that size at the chosen frame rate, the encoder is configured at the highest rate it supports for the size and the frame timing comes from the per-frame timestamps, so the file keeps both its resolution and its frame rate — encoding just takes longer. The output is downscaled only when the size itself is beyond every encoder on the device, and the app tells you before and after the job when that happens.
- Audio encoder-priming samples with negative timestamps (common in AAC files) are dropped, since MP4 muxing does not accept them; they are silent.
- Sources that are already at or above the chosen frame rate are resampled to exactly that rate (frames are dropped, not interpolated).

## 📄 License

[MIT](LICENSE) © 2026 mininxd
