# HAPme

High-speed GPU-accelerated HAP video encoder for **Windows (Vulkan + Zero-Copy NVDEC)** and **macOS Apple Silicon (Metal + VideoToolbox)**.

## Supported Codecs
- **HAP** (`Hap1` — BC1 / DXT1)
- **HAP Alpha** (`Hap5` — BC3 / DXT5)
- **HAP Q** (`HapY` — Scaled YCoCg-DXT5)
- **HAP Q Alpha** (`HapM` — Dual-Texture YCoCg-DXT5 + BC4 Alpha)
- **HAP Alpha Only** (`HapA` — BC4 / RGTC1)
- **HAP R** (`Hap7` — BC7 Modes 1/5/6/7)

## Features
- Native GPU compute encoding (`wgpu` Vulkan / Metal) with smooth-gradient BC1/YCoCg/BC7 optimization
- Zero-copy **NVDEC → CUDA → Vulkan** hardware decoding on Windows NVIDIA GPUs (H.264 / HEVC 8-bit & 10-bit)
- **VideoToolbox** hardware decoding on macOS Apple Silicon (`aarch64-apple-darwin`)
- Accurate **BT.709 / BT.601 / BT.2020** color space conversion + 10-bit `P016` ordered Bayer dithering
- Lossless **Smart Rendering** for existing HAP `.mov` files (chunking, trim, 4px crop)
- Desktop workstation UI (**TouchDesigner UI** dark theme) + headless `hap-cli`

## Releases
Prebuilt binaries for **Windows x64** and **macOS Apple Silicon (arm64)** are published automatically via GitHub Actions on version tags (`v*`).
