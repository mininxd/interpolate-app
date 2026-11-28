<div align="center">

# 🎞️ Interpolate

**Turn any video into buttery-smooth 60, 90 or 120 fps — entirely on your phone.**

[![Build](https://github.com/mininxd/interpolate-app/actions/workflows/build.yml/badge.svg)](https://github.com/mininxd/interpolate-app/actions/workflows/build.yml)
[![Version](https://img.shields.io/badge/version-1.0-7C4DFF)](https://github.com/mininxd/interpolate-app/releases)
[![minSdk](https://img.shields.io/badge/minSdk-29%20(Android%2010)-3DDC84?logo=android&logoColor=white)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Kotlin](https://img.shields.io/badge/Kotlin-2.4.21-7F52FF?logo=kotlin&logoColor=white)](https://kotlinlang.org)
[![Jetpack Compose](https://img.shields.io/badge/Jetpack%20Compose-Material%203%20Expressive-4285F4?logo=jetpackcompose&logoColor=white)](https://developer.android.com/jetpack/compose)

</div>

> 🇮🇩 **Ringkasan:** Interpolate adalah aplikasi Android (Jetpack Compose + Material 3 Expressive, antarmuka berbahasa Inggris) yang mengubah video apa pun menjadi 60, 90, atau 120 fps langsung di perangkat. Frame sisipan dibuat di GPU (OpenGL ES) dengan estimasi gerak ringan, lalu di-encode ulang memakai encoder hardware. Audio asli disalin tanpa encode ulang, dan hasilnya tersimpan di `Movies/Interpolate`. Tanpa FFmpeg, tanpa internet, tanpa akun.

---

## ✨ Features

- **60, 90 or 120 fps output** — pick the target in the app. 24, 25, 30, 50 fps or variable-frame-rate phone recordings are retimed onto a constant frame-rate grid.
- **Two interpolation modes**
  - **Motion** — GPU block-matching motion estimation + motion-compensated warping, with automatic fallback to blending where the warp is unreliable (occlusions, scene cuts).
  - **Blend** — classic frame blending; the lightest option for older devices.
- **Hardware all the way** — `MediaCodec` decode → OpenGL ES 2.0 shaders → `MediaCodec` encode. No FFmpeg, no native libraries, ~2 MB APK.
- **H.264 or HEVC** output (HEVC is offered only when your device has an encoder for it).
- **Original audio kept** — the audio track is copied bit-for-bit (passthrough), interleaved with the new video.
- **Runs in the background** — a WorkManager foreground job with a progress notification and a cancel action; you can leave the app.
- **Saved to `Movies/Interpolate`** via MediaStore, then open or share it straight from the app.
- **Pick from the Photo Picker or any file provider** (SAF), or share a video *to* Interpolate from another app.
- **Material 3 Expressive UI** — `MaterialExpressiveTheme`, expressive motion scheme, `LargeFlexibleTopAppBar`, `ContainedLoadingIndicator`, `LinearWavyProgressIndicator`, connected `ToggleButton` groups, shape-morphing buttons and `MaterialShapes`. Dynamic color on Android 12+, light & dark themes, themed (monochrome) adaptive icon.
- English-only UI (the app is locked to the `en` locale).

## 📸 Screenshots

Real captures from v1.0 running on an Android 15 emulator (light theme, no dynamic color wallpaper).

| Pick | Selected | Interpolating | Done |
|:---:|:---:|:---:|:---:|
| <img src="docs/screenshots/home.png" width="200" alt="Pick a video"> | <img src="docs/screenshots/selected.png" width="200" alt="Video selected"> | <img src="docs/screenshots/progress.png" width="200" alt="Interpolating"> | <img src="docs/screenshots/done.png" width="200" alt="Done"> |

## 🧠 How the interpolation works

```mermaid
flowchart LR
    A[Video file<br/>Photo Picker / SAF] --> B[MediaExtractor]
    B -->|video samples| C[MediaCodec decoder<br/>hardware]
    B -->|audio samples| M
    C -->|Surface| D[SurfaceTexture<br/>OES texture]
    D --> E[Copy to RGBA frame ring<br/>prev / next]
    E --> F[Luma ÷8 downsample]
    F --> G[Block-matching<br/>motion search ±5 texels]
    G --> H[3×3 vector smoothing]
    E --> I[Composite shader<br/>warp prev & next to time t,<br/>blend, occlusion fallback]
    H --> I
    I -->|EGL window surface<br/>eglPresentationTimeANDROID| J[MediaCodec encoder<br/>H.264 / HEVC, 60 / 90 / 120 fps]
    J --> M[MediaMuxer MP4]
    M --> N[MediaStore<br/>Movies/Interpolate]
```

1. **Decode to the GPU.** The hardware decoder renders straight into a `SurfaceTexture`, so frames never touch the CPU.
2. **Keep two frames.** Each decoded frame is copied into a two-slot RGBA ring (`prev`, `next`) together with its presentation timestamp (PTS).
3. **Constant output clock.** Output timestamps are `t₀ + k / targetFps`. For every output time between `prev.pts` and `next.pts`, the phase `α = (t − prev) / (next − prev)` is computed from the *real* PTS values, so variable-frame-rate input comes out smooth and constant-rate.
4. **Lightweight motion estimation** (Motion mode, once per source frame pair): both frames are reduced to 1/8-resolution luma, then a fragment shader does an exhaustive ±5-texel search (≈ ±40 px at full resolution) with a 5-tap SAD and a small bias towards short vectors. A second pass smooths the vector field, weighting reliable vectors more.
5. **Synthesis.** The composite shader samples `prev` at `p + α·d` and `next` at `p − (1−α)·d`, blends them by `α`, and where the two warped samples disagree it smoothly falls back to a plain cross-fade, which hides artefacts at occlusions and scene cuts.
6. **Encode & mux.** The result is drawn into the encoder's input surface with `eglPresentationTimeANDROID`; the hardware encoder produces H.264/HEVC at the chosen frame rate, and `MediaMuxer` interleaves it with the untouched original audio. The finished MP4 is published to `Movies/Interpolate`.

Everything uses OpenGL ES 2.0 and stock Android media APIs, so it is light on memory and battery and works on practically every Android 10+ device.

## 📥 Download

- **Releases:** grab the signed APK from the [Releases page](https://github.com/mininxd/interpolate-app/releases) (published automatically for every `v*` tag).
- **Latest build:** open the [Actions tab](https://github.com/mininxd/interpolate-app/actions/workflows/build.yml), pick the newest green run and download the **`Interpolate-v1.0-release`** artifact (a zip containing the APK and its SHA-256).

Install the APK on your device (allow installs from your browser/file manager when asked).

### Requirements

| | |
|---|---|
| Android | 10 (API 29) or newer |
| GPU | OpenGL ES 2.0 |
| Target SDK | 36 · compiled against SDK 37.2 |

## 🛠️ Build from source

```bash
git clone https://github.com/mininxd/interpolate-app.git
cd interpolate-app
# JDK 17 and the Android SDK are required (ANDROID_HOME or local.properties: sdk.dir=...)
./gradlew assembleRelease
# -> app/build/outputs/apk/release/Interpolate-v1.0-release.apk
```

Debug build (installs side by side with the release as `io.github.mininxd.interpolate.debug`):

```bash
./gradlew installDebug
```

CI does exactly the same in [`.github/workflows/build.yml`](.github/workflows/build.yml): JDK 17 + Gradle wrapper → `assembleRelease` → artifact upload, plus a GitHub Release when a `v*` tag is pushed:

```bash
git tag v1.0 && git push origin v1.0
```

## 🔏 Signing

Release builds are signed with the keystore committed at [`keystore/release.jks`](keystore/release.jks) so that CI produces installable, update-compatible APKs without any secrets.

| | |
|---|---|
| Keystore | `keystore/release.jks` (JKS, RSA 4096, valid until 2126) |
| Certificate | `CN=Mininxd, O=Mininxd, C=ID` |
| Alias | `interpolate` |
| Store password | `interpolate-mininxd` |
| Key password | `interpolate-mininxd` |
| SHA-256 | `FB:F2:53:6D:35:9D:F3:33:15:AE:6D:99:6B:A4:B2:16:57:85:2D:6A:D1:AF:48:DE:41:AD:E3:AB:F8:05:5B:0F` |

The values can be overridden with environment variables (`INTERPOLATE_KEYSTORE`, `INTERPOLATE_STORE_PASSWORD`, `INTERPOLATE_KEY_ALIAS`, `INTERPOLATE_KEY_PASSWORD`) or Gradle properties (`interpolate.keystore`, `interpolate.storePassword`, `interpolate.keyAlias`, `interpolate.keyPassword`).

> ⚠️ Because the key and its passwords are public, anyone can sign an APK that looks like an update of this app. That is a deliberate trade-off for an open hobby project; if you fork it for distribution, generate your own key and pass it in through CI secrets.

## 🧰 Tech stack

| Area | Library / API | Version |
|---|---|---|
| Language | Kotlin (AGP built-in Kotlin) | 2.4.21 |
| Build | Android Gradle Plugin · Gradle | 9.5.3 · 9.9.3 |
| UI | Jetpack Compose BOM | 2026.11.01 |
| Design | Material 3 (Expressive APIs) | 1.5.0 |
| Background work | WorkManager | 2.12.0 |
| Activity / Lifecycle | activity-compose · lifecycle | 1.13.0 · 2.11.1 |
| Media | MediaExtractor, MediaCodec, MediaMuxer, MediaStore | platform |
| Rendering | EGL14 + OpenGL ES 2.0 (GLSL ES 1.00) | platform |

## 📁 Project layout

```
app/src/main/java/io/github/mininxd/interpolate/
├── MainActivity.kt            # entry point, share-target handling
├── InterpolateApp.kt          # notification channel
├── engine/
│   ├── VideoInterpolator.kt   # decode → GL → encode → mux pipeline, 60/90/120 fps retiming
│   ├── FrameRenderer.kt       # GL passes: copy, luma, motion search, smoothing, composite
│   ├── Shaders.kt             # GLSL ES 1.00 shaders
│   ├── EglCore.kt / GlUtil.kt # EGL + GL helpers
│   ├── VideoProbe.kt          # metadata & thumbnail
│   └── OutputStore.kt         # MediaStore publishing (Movies/Interpolate)
├── work/InterpolateWorker.kt  # foreground WorkManager job + notification
└── ui/                        # Compose screens, ViewModel, Material 3 Expressive theme
```

## ⚠️ Known limitations

- Interpolation quality is that of a fast block-matching method: very fast motion (> ~40 px per source frame), thin repeating patterns or heavy motion blur can produce soft or ghosted in-between frames.
- HDR / 10-bit sources are processed through an 8-bit RGBA path (output is SDR).
- Audio is copied only if its codec is supported by the MP4 muxer (AAC, AMR, Opus…); otherwise the video is saved without audio and the app tells you.
- If the device encoder cannot handle the source resolution at the chosen frame rate, the output is downscaled to the largest size it supports, and the app tells you before and after the job.
- Audio encoder-priming samples with negative timestamps (common in AAC files) are dropped, since MP4 muxing does not accept them; they are silent.
- Sources that are already at or above the chosen frame rate are resampled to exactly that rate (frames are dropped, not interpolated).

## 📄 License

[MIT](LICENSE) © 2026 mininxd
