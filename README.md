# Quantum Video Upscaler

![QVU comparing a 480p source with its 4K upscale](assets/screenshots/compare.png)

Quantum Video Upscaler (QVU) is a native macOS app that turns low-resolution footage into clean, detailed 4K, 6K or 8K
video, entirely on your Mac. No account, no cloud, no per-minute cost: your footage never leaves the machine.

It chains two restorers you can tune shot by shot:

- **SeedVR2** (3B, 7B, 7B sharp) is a diffusion video restorer that rebuilds detail the source never had: faces, hair,
  fabric, text. It works on whole shots, so detail stays consistent from frame to frame.
- **Hone 1.0** is a fast upscaler with denoise, sharpen and film grain controls, set automatically from the shot or by hand.

## What you can do

- **Open a clip and pick a preset** by output resolution (720p, 1080p, 4K, 6K, 8K) and quality: *Fast* (Hone only),
  *Balanced* (SeedVR2 3B), *Detail* (SeedVR2 7B sharp) or *Detail Stable* (*Detail* with temporal stabilisation against
  fine-detail shimmer). Every setting stays editable.
- **Compare before you commit**: split view, side by side or A/B between the source, a single preview frame, or any
  finished render of the same shot.
- **Render only the part you need** by setting In and Out points on the filmstrip.
- **Keep motion steady**: optional temporal stabilisation removes the shimmer upscalers can add to fine texture.
- **Finish for your grade**: ProRes 422 HQ in Rec.709, or a flat / DaVinci Wide Gamut Intermediate log output for
  grading, with the original audio kept.
- **Queue as much as you like**: several shots, several versions of one shot, each in its own tab. QVU renders them one
  at a time, keeps your Mac awake, checks memory before starting a job and never overwrites an earlier render.

## Requirements

- A Mac with Apple Silicon (M1 or later) running macOS 14 or newer.
- **Memory**: Hone runs on any Apple Silicon Mac. SeedVR2 needs about 22 GB to render a 480p shot ×2, and more for bigger
  outputs, so 32 GB of memory or more is recommended. QVU shows its estimate for every job and warns before one would not
  fit.
- **Disk**: 3 to 9 GB per installed SeedVR2 model (the install sheet shows the exact numbers). Renders are ProRes: plan for large files.

## Install

1. Download `Quantum-Video-Upscaler-1.0.0.dmg`, open it and drag **Quantum Video Upscaler** onto **Applications**.
2. QVU is not notarized yet. The first time, right-click the app and choose **Open**, or clear the quarantine flag once
   with `xattr -dr com.apple.quarantine "/Applications/Quantum Video Upscaler.app"`.
3. Launch QVU and open a video: drag it onto the window or use **File > Open…** (⌘O).

Everything QVU needs is inside the app; there is nothing else to install.

## First run: installing a model

![Installing a SeedVR2 model](assets/screenshots/install-model.png)

QVU ships without model weights. Open **Models…** in the status bar, then pick a SeedVR2 model and a precision. QVU
recommends the precision that suits your Mac:

- **q8** stays closest to the original model.
- **q6** is smaller and lighter, and looked the same as q8 in our comparisons.

**Install** downloads the model at that precision from Hugging Face (ByteDance's official checkpoints, converted to MLX:
[8-bit](https://huggingface.co/exalandru/seedvr2-8bit-mlx), [6-bit](https://huggingface.co/exalandru/seedvr2-6bit-mlx))
and checks every file's SHA-256. A cancelled download resumes where it stopped. Hone (5 MB) installs by itself the first
time you use it.

| Model | Download and on disk (q8 / q6) | Best for |
|---|---|---|
| SeedVR2 3B | 3.7 / 2.8 GB | Faster renders, the *Balanced* presets |
| SeedVR2 7B | 8.8 / 6.8 GB | Natural restoration |
| SeedVR2 7B sharp | 8.8 / 6.8 GB | The most detail, the *Detail* and *Detail Stable* presets |

The SeedVR2 models share one 0.5 GB VAE, downloaded once.

## Where your files are

| What | Where |
|---|---|
| Renders | `~/Movies/QVU`, or the folder you choose in Settings or for a single job |
| Models, queue and settings | `~/Library/Application Support/com.exalandru.qvu/` |

To remove QVU completely, delete the app and that Application Support folder.

## Models and licences

| Component | Maker | Licence |
|---|---|---|
| [SeedVR2](https://github.com/ByteDance-Seed/SeedVR), official checkpoints converted to MLX: [exalandru/seedvr2-8bit-mlx](https://huggingface.co/exalandru/seedvr2-8bit-mlx), [exalandru/seedvr2-6bit-mlx](https://huggingface.co/exalandru/seedvr2-6bit-mlx) | ByteDance Seed | Apache-2.0 |
| [Real-ESRGAN general x4v3](https://github.com/xinntao/Real-ESRGAN), weights from [mlx-community](https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3) | Xintao Wang | BSD-3-Clause |

The full notices ship in the app (`Quantum Video Upscaler.app/Contents/Resources/THIRD-PARTY-NOTICES.md`). QVU itself is Apache-2.0 (see
[LICENSE](LICENSE)).

## Building from source

You need Xcode with its Metal Toolchain component (`xcodebuild -downloadComponent MetalToolchain`), nothing else.

```sh
make app       # dist/Quantum Video Upscaler.app
make install   # copy it to /Applications
make dmg       # dist/Quantum-Video-Upscaler-<version>.dmg
make test      # engine and app test suites
make help      # every target
```

All media I/O uses the AVFoundation, VideoToolbox, CoreVideo and ImageIO frameworks of macOS, so there is no third-party
media tool to build or bundle. Sources macOS cannot open (MKV, AVI, MXF, TS, DNxHD, ...) are refused with a message that
names the file: convert them to ProRes, H.264 or HEVC first. The app lives in `src/app` and the MLX engine that runs every stage in `src/engine`. The app also ships a command line,
`Quantum Video Upscaler.app/Contents/MacOS/qvu-cli`, with the same queue and model installer (`qvu-cli help`).
