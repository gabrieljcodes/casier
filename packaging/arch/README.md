# Arch Linux / CachyOS Packaging

This directory provides a `PKGBUILD` to build and install `casier`, `casierd`, and `casier-ui` outside NixOS.

## Install from source

```bash
cd packaging/arch
makepkg -si
```

## Optional runtime dependencies

- `llama-cpp` + `ggml-cuda`: local VLM triage with NVIDIA CUDA acceleration (on CachyOS/Arch, `onnxruntime-cpu` also provides `/usr/lib/libonnxruntime.so`).
- `tesseract`, `tesseract-data-eng`, `tesseract-data-por`: OCR for screenshots and PDFs.
- `ffmpeg`, `poppler`, `yt-dlp`: media extraction helpers.

## Verify & enable daemon

```bash
casier doctor
casier models pull
systemctl --user enable --now casierd
```

The installed systemd unit (`/usr/lib/systemd/user/casierd.service`) automatically sets `ExecStart=/usr/bin/casierd` and `ORT_DYLIB_PATH=/usr/lib/libonnxruntime.so`.
