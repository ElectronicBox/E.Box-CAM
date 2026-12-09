<div align="center">

# ⚡ E.Box Cam

### TensorRT-accelerated live face cam — built for speed, tuned for NVIDIA

**v1.0.0 · ElectronicBox Edition**

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D6.svg?logo=windows&logoColor=white)](#-before-you-download)
[![GPU: NVIDIA](https://img.shields.io/badge/GPU-NVIDIA%20%C2%B7%20TensorRT%20%C2%B7%20CUDA-76B900.svg?logo=nvidia&logoColor=white)](#-gpu-compatibility)
[![Tested on RTX 4090](https://img.shields.io/badge/tested%20on-RTX%204090-76B900.svg?logo=nvidia&logoColor=white)](#-gpu-compatibility)
[![Python bundled](https://img.shields.io/badge/python-3.13%20bundled-3776AB.svg?logo=python&logoColor=white)](#-quick-start)
[![Zero install](https://img.shields.io/badge/install-zero%20%E2%80%94%20fully%20portable-orange.svg)](#-quick-start)

[![GitHub stars](https://img.shields.io/github/stars/ElectronicBox/E.Box-CAM?style=flat&color=ffd700)](../../stargazers)
[![Last commit](https://img.shields.io/github/last-commit/ElectronicBox/E.Box-CAM)](../../commits/main)
[![Repo size](https://img.shields.io/github/repo-size/ElectronicBox/E.Box-CAM)](../../)

</div>

---

## 🧐 What is this?

**E.Box Cam** is a portable, real-time **live face-swap studio** for Windows. Point your webcam at yourself, pick a source identity from your library, and your face is swapped live — on stream, on a call, or in any app that sees your camera pipeline.

Unlike typical installs, it needs **nothing**: no Python, no pip, no CUDA Toolkit, no Visual Redistributables. A complete Python 3.13 runtime with TensorRT, CUDA, PyTorch and OpenCV ships beside the code, and a launcher probe picks the fastest engine your GPU supports — automatically.

> ⚠️ This repository contains the **application code only** (the "lite" part). The heavy runtime bundle is distributed separately via [Releases](../../releases) because GitHub caps individual files at 100 MB. See [📦 Getting the runtime bundle](#-getting-the-runtime-bundle).

---

## ✨ What makes it different

| | Feature | What it does for you |
|:-:|---|---|
| 🚀 | **TensorRT engine** | The swap model is compiled into an optimized engine **for your exact GPU** the first time you run it, then cached. Live swapping runs at detection speed with near-instant launches afterwards. This is the single biggest reason E.Box Cam feels faster than stock builds. |
| 🧑‍🦲 | **Bald Mode** | A dedicated forehead-contour alpha preset that tightens the upper paste boundary — so the *source's* hairline never bleeds onto bald or receding-hairline subjects. Toggle it and the mask geometry adapts. |
| 📚 | **Live Face Library** | Point the app at a folder of identity images and get a thumbnail grid instantly. Switch identities mid-stream with a **300 ms crossfade** — no restart, no file picking dialogs. |
| 🎛️ | **Refinement suite** | Sharpness, transparency (opacity), mouth-mask size, multi-face mode, live mirror and an FPS readout — all tweakable live and remembered between sessions. |
| 🔍 | **Smart detection cadence** | Detection runs on an adaptive interval while every frame gets the latest alignment, keeping motion smooth even when the swap model is the bottleneck. |
| 🧰 | **Zero-install portable** | Bundled Python + FFmpeg + GPU stack. Copy the folder, double-click `RUN.bat`. Runs from a USB stick if you want. |
| 🧭 | **Automatic engine probe** | The launcher tests your machine at startup: **TensorRT → CUDA → CPU**, and tells you which one won. |
| 🎨 | **Live GPU status UI** | Redesigned dark Material-style interface with real-time backend chips — you always see whether TensorRT, CUDA or CPU is driving the swap. |
| 🕐 | **Honest busy states** | Long one-time steps (model downloads, first GPU-engine build) show a live spinner + elapsed-time dialog, so you always know the app is working, not frozen. |

---

## 🖥️ GPU compatibility

The first run compiles a TensorRT engine **matched to your GPU architecture**, so compatibility depends on your card:

| GPU class | Experience |
|---|---|
| **RTX 50 / 40 / 30 / 20 series** | ✅ Full TensorRT acceleration — the intended experience |
| **NVIDIA Volta+ (T4, V100, A-series…)** | ✅ TensorRT acceleration |
| **GTX 10 / 16 series (Pascal/Turing-early)** | ⚠️ Runs via **CUDA fallback** (launcher detects TensorRT is unavailable and switches automatically) — good, just slower |
| **Older NVIDIA (Maxwell & below)** | ⚠️ CUDA fallback only, if your driver supports it |
| **AMD / Intel GPUs** | ❌ Not supported by this build (NVIDIA-only stack). CPU fallback exists but is very slow |
| **CPU only** | 🐢 Works as a last resort — expect slideshow speeds |

> 🏁 **Reference hardware: NVIDIA GeForce RTX 4090** (Ada, `sm_89`) — the engine cache shipped in development was built and validated on it. Any RTX card should behave the same or better relative to its class.
>
> 📝 Engine caches are **machine-specific**: a `.engine` file built on one GPU/driver combination will not be reused on another. Every PC builds its own on first run — that's normal and one-time.

**Driver requirement:** a recent NVIDIA driver from the CUDA-12 era or newer (2023+, roughly driver 530+). Game Ready or Studio both work.

---

## 📋 Before you download

Read this once and the whole experience makes sense:

- 💾 **Disk space:** ~9 GB free (runtime ≈ 7 GB + models ≈ 0.6 GB + GPU engine ≈ 0.3 GB + ffmpeg).
- 🌐 **Internet, first run only:** the app auto-downloads the identity models (~600 MB: `inswapper` + InsightFace `buffalo_l` pack) from Hugging Face. Nothing is bundled in this repo.
- ⏳ **First run takes a few minutes:** after models download, TensorRT compiles the GPU engine **once** (1–5 min). A dialog with a spinner and elapsed timer shows progress — the app is *not* frozen. Every launch after that is instant.
- 🖥️ **Windows 10/11, 64-bit.** No admin rights needed; the app is fully self-contained in its folder.
- 🛡️ **SmartScreen / antivirus** may warn about the unsigned portable runtime — it's a false positive pattern for repackaged Python runtimes. All application source is right here in this repo, and the runtime is a standard portable CPython + pip packages.
- 🎥 **Camera:** any standard Windows webcam or capture device (enumerated automatically in the app).
- ⚖️ **Use it ethically.** Never swap onto footage of people without consent. Deepfake misuse harms real people — the author does not support or endorse it, and the project is explicitly a personal, non-commercial effort.

---

## 🚀 Quick start

### 1️⃣ Get the code
Download this repository (ZIP or `git clone`), or grab the source from [Releases](../../releases).

### 2️⃣ 📦 Getting the runtime bundle
Download these **four files** from the [Releases page](../../releases) and place them in your **project folder** (next to `RUN.bat`):

- `E.Box-CAM-runtime.tar.xz.001`
- `E.Box-CAM-runtime.tar.xz.002`
- `E.Box-CAM-runtime.tar.xz.003`
- `extract-runtime.bat`

Then double-click **`extract-runtime.bat`** — it automatically combines the three parts and unpacks `python-runtime\` and `ffmpeg-bin\` in place (uses Windows' built-in `tar`; needs Windows 10 1803+ or 11). Verify your downloads against the SHA256 values in `E.Box-CAM-runtime-parts.sha256.txt` if anything looks off.

You then end up with:

```
E.Box-CAM\
├── RUN.bat              ← launcher (this repo)
├── modules\             ← application code (this repo)
├── config\              ← settings & GPU probe (this repo)
├── assets\              ← icon (this repo)
├── models\              ← identity models (auto-downloaded on first run)
├── python-runtime\      ← bundled Python 3.13 + torch + TensorRT (Releases)
└── ffmpeg-bin\          ← ffmpeg / ffprobe (Releases)
```

> ℹ️ The repo ships `models\`, `python-runtime\` and `ffmpeg-bin\` as **empty placeholder folders** (kept in git via `.gitkeep`), so the layout is complete right after cloning — the runtime bundle simply fills them in.

### 3️⃣ Run it
Double-click **`RUN.bat`**. It probes your GPU, prints which engine won, and opens the app.

### 4️⃣ First launch
Pick a folder in **Source Image Library** → select an identity → press **⚡ START**. On the very first start the app downloads models and builds your GPU engine (one time only, with a live progress dialog). After that: instant.

---

## ❓ FAQ

**Why is the repo only ~0.5 MB?**
Intentionally. GitHub hard-limits files to 100 MB and the GPU stack is ~7 GB, so this repo carries the *code* while the runtime ships as a Release archive. Lite repo = fast clones, easy review, easy diffs.

**Can I copy `config\trt_cache\*.engine` to another PC to skip the first-run build?**
No. The engine is compiled for a specific GPU model, driver and library version. Another machine rebuilds its own — that's by design.

**It says "TensorRT is unavailable. Using CUDA." — is something wrong?**
No. The launcher probed your GPU and picked the best available engine. CUDA is still fully hardware-accelerated; TensorRT is simply faster for the swap model.

**Does it record or stream anything by itself?**
No. E.Box Cam processes your live camera feed locally. Everything stays on your machine except the one-time model download.

**AMD GPU / Mac / Linux?**
Not this build — it's an NVIDIA-targeted Windows portable.

---

## 📜 License

- **Code:** [AGPL-3.0](LICENSE).
- **Personal project:** E.Box Cam is ElectronicBox's personal, non-commercial build. There is **no commercial support, warranty, or SLA** — it is provided as-is. The author maintains it for personal use and shares it hoping it's useful.
- **Models:** `inswapper` and the InsightFace `buffalo_l` pack are downloaded at runtime from Hugging Face and remain subject to their own terms — personal/ethical use only.

<div align="center">

**Made with ☕ by [ElectronicBox](https://github.com/ElectronicBox)**

*If E.Box Cam saved you time, consider a ⭐ — it helps others find it.*

</div>