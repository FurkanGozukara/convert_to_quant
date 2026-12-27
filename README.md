<!-- SECOURSES:START -->
<div align="center">

# convert_to_quant: Safetensors to INT8, FP8 and NVFP4 for ComfyUI

**The SECourses copy of convert_to_quant, the quantization tool behind the Model Quantizer tab of our Musubi trainer, with a tested FLUX.2 Klein recipe.**

<a href="https://www.patreon.com/posts/137551634"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Musubi Tuner App: 1-Click LoRA &amp; Fine-Tune Training With 435 Presets"></a>
<a href="https://furkangozukara.com/apps/musubi-tuner-app-1-click-lora-fine-tune-training-with-435-presets/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/@SECourses"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Musubi Tuner App: 1-Click LoRA & Fine-Tune Training With 435 Presets](https://www.patreon.com/posts/137551634)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [silveroxides/convert_to_quant](https://github.com/silveroxides/convert_to_quant)

convert_to_quant by silveroxides shrinks a safetensors model to INT8, FP8, NVFP4 or MXFP8 and uses learned rounding to keep the weights close to the original. ComfyUI can then load the smaller file.

SECourses Musubi Trainer uses this tool in its Model Quantizer tab, so members can choose a model preset and click instead of writing commands. In our test there, the 4.2 GB Anima-Base became a 2.3 GB INT8 ConvRot file in about a minute.

This copy adds a measured INT8 and INT4 ConvRot recipe for FLUX.2 Klein Base 9B, a MiniMax H3 layer filter, and a rule that excluded layers always stay unquantized. The numbers are in [FLUX2_KLEIN_CONVROT_RESEARCH.md](https://github.com/FurkanGozukara/convert_to_quant/blob/main/FLUX2_KLEIN_CONVROT_RESEARCH.md).

## 📖 Guides on furkangozukara.com

- [Musubi Tuner App: 1-Click LoRA & Fine-Tune Training With 435 Presets](https://furkangozukara.com/apps/musubi-tuner-app-1-click-lora-fine-tune-training-with-435-presets/): SECourses Musubi Tuner trains LoRAs and full fine-tunes of Qwen Image, Wan 2.2, FLUX 2, Z Image and LTX 2.3 on Windows or cloud GPUs with 435 ready presets.
- [FLUX 3 Klein ComfyUI and SwarmUI Setup: Files, VRAM, Speed](https://furkangozukara.com/guides/flux-3-klein-comfyui-swarmui-setup/): Run FLUX 3 Klein in ComfyUI or SwarmUI: the right files for 8 to 32 GB, first-test settings, photo edit and layout box steps, and measured GPU timings.
- [CUDA Out of Memory in ComfyUI: Fixes by Error Text and Stage](https://furkangozukara.com/guides/fix-cuda-out-of-memory-comfyui-swarmui/): CUDA out of memory in ComfyUI or SwarmUI? Match the error and failing node to its fix, see why --lowvram stopped helping, and what lower VRAM cost in 3 tests.
- [How to Train a LoRA on a Low VRAM GPU (6 GB and 8 GB)](https://furkangozukara.com/guides/train-lora-on-low-vram-gpu/): Train LoRA on low VRAM GPU cards with 6 GB or 8 GB. See which models and trainers fit, how block swap and FP8 cut VRAM, and how to free VRAM before you start.

## 🧩 Related SECourses apps and posts

- **[BF16 vs GGUF Q8 vs FP8 Scaled vs NVFP4: Quality and Speed Comparison](https://www.patreon.com/posts/148472710)**: BF16, GGUF Q8, FP8 Scaled and NVFP4 precisions compared for speed and quality in ComfyUI with CUDA 13; NVFP4 ran 87% faster than GGUF Q8 on Z Image Turbo. ([guide](https://furkangozukara.com/apps/bf16-vs-gguf-q8-vs-fp8-scaled-vs-nvfp4-quality-and-speed-comparison/))
- **[NVFP4 Model Converter Gradio App for FLUX: Windows & Linux](https://www.patreon.com/posts/148217625)**: NVFP4 Model Converter app quantizes FLUX models to NVFP4, which runs 100%+ faster than BF16, FP8 or GGUF; the FLUX SRPO NVFP4 result is only 6.32 GB. ([guide](https://furkangozukara.com/apps/nvfp4-model-converter-gradio-app-for-flux-windows-linux/))
- **[ComfyUI Auto Installer: 1-Click Windows, Linux & Cloud With Presets](https://www.patreon.com/posts/105023709)**: ComfyUI auto installer that sets up Sage Attention, Triton, xFormers and Flash Attention in one click, with ready presets for image, video and lip sync models. ([guide](https://furkangozukara.com/apps/comfyui-auto-installer-1-click-windows-linux-cloud-with-presets/))

## ❓ Questions and answers

**Is there a GUI for convert_to_quant?**

Yes, the Model Quantizer tab of SECourses Musubi Trainer. The installer is in the [trainer post on Patreon](https://www.patreon.com/posts/137551634).

**INT8 or INT4 for FLUX.2 Klein 9B?**

INT8 for quality: it stayed closer to BF16 than FP8 Scaled in our measurements. The compact INT4 file is 33% smaller, but its images were not as good as FP8 Scaled.

**Do I need the trainer to use this tool?**

No. It also works from the command line, as the original instructions below explain.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

---

## Original project README

<!-- SECOURSES:END -->

# convert_to_quant

**Convert safetensors weights to quantized formats (FP8, INT8, NVFP4, MXFP8) with learned rounding optimization for ComfyUI inference.**

[![PyPI version](https://badge.fury.io/py/convert-to-quant.svg)](https://badge.fury.io/py/convert-to-quant)
[![GitHub release](https://img.shields.io/github/v/release/silveroxides/convert_to_quant)](https://github.com/silveroxides/convert_to_quant/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Installation

```bash
pip install convert-to-quant
```

**Or install from source:**

```bash
git clone https://github.com/silveroxides/convert_to_quant.git
cd convert_to_quant
pip install -e .
```

---

## Requirements Summary

| Feature | Requirement |
|---------|-------------|
| **Minimum (FP8/INT8)** | Python 3.10+, PyTorch 2.8+, CUDA 12.8+ |
| **Full (NVFP4/MXFP8)** | Python 3.12+, PyTorch 2.10+, CUDA 13.0+, **[comfy-kitchen](https://github.com/silveroxides/comfy-kitchen)** |
| **Bundled legacy INT8 runtime kernels** | Optional Triton (Linux native, Windows via `triton-windows`) |
| **ConvRot** | SciPy (installed automatically) |

> [!IMPORTANT]
> **PyTorch must be installed manually** with the correct CUDA version for your GPU.
> This package does not install PyTorch automatically to prevent environment conflicts.

---

## Detailed Installation (GPU-Specific)

### 1. Install PyTorch
Visit [pytorch.org](https://pytorch.org/get-started/locally/) to get the correct install command.

**Examples:**

```bash
# CUDA 13.0 (Required for Blackwell NVFP4/MXFP8)
pip install torch --index-url https://download.pytorch.org/whl/cu130

# CUDA 12.8 (Stable)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# CPU only
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Optional: Triton (bundled legacy/custom runtime kernels)

Weight conversion and current ComfyUI tensor/row INT8 layouts do not require Triton. Install it only when using the bundled Triton runtime kernels.

```bash
# Linux for torch 2.12+
pip install -U "triton<3.8"

# Windows for torch 2.10 and 2.11
pip install -U "triton-windows<3.7"
# Windows for torch 2.12+
pip install -U "triton-windows<3.8"
```

### 3. Optional: Blackwell formats (NVFP4/MXFP8)

```bash
pip install -U "comfy-kitchen>=0.2.18,<0.3"
```

---

## Quick Start
### Use the command 'ctq -hf' to view arguments for layer exclusion presets for various models

```bash
# All examples include metadata and comfy_quant layers for ComfyUI compatible quantization.
# Examples utilize low memory overhead argument to reduce peak RAM/VRAM usage.

# Basic FP8 Tensorcore quantization without learned rounding
ctq -i model.safetensors -o model-fp8mixed.safetensors --comfy_quant --save-quant-metadata --simple --low-memory

# INT8 Row-Wise quantization without learned rounding
ctq -i model.safetensors -o model-int8mixedrow.safetensors --int8 --scaling_mode row --comfy_quant --save-quant-metadata --simple --low-memory

# Blackwell MXFP8 quantization without learned rounding
ctq -i model.safetensors -o model-mxfp8mixed.safetensors --mxfp8 --comfy_quant --save-quant-metadata --simple --low-memory
```

### LTX-2.5 22B HQ INT8 ConvRot

The specialized LTX-2.5 workflow streams the original BF16 checkpoint into a native ComfyUI mixed BF16/INT8 ConvRot file. It reproduces the validated per-row MSE clipping and per-layer group-size search, keeps the video-sensitive projections in BF16, and writes a JSON quality report beside the output.

```bash
ctq -i ltx-2.5-22b-dev-transformer-bf16.safetensors --ltx25-convrot-hq
```

`--ltx25-variant auto` detects `dev` or `distilled` from the filename. The default `--ltx25-recipe video` produces the recommended approximately 22 GB checkpoint; `compact` and `full` expose the intermediate sensitivity recipes. The converter validates the known 48-block, 1,440-linear LTX-2.5 22B architecture before writing and rejects already-quantized inputs.

### FLUX.2 Klein Base 9B measured ConvRot presets

The specialized Klein compiler streams the original BF16 checkpoint into a native ComfyUI mixed-precision file and validates the exact 8-double-block + 24-single-block, 112-projection architecture. Routing is supplied by a versioned JSON policy so a calibration result can be reviewed and reproduced independently of the converter.

```bash
# Measured all-W8 transformer route; non-projection tensors stay BF16.
ctq -i flux-2-klein-base-9b.safetensors \
  -o flux-2-klein-base-9b-int8-convrot-hq.safetensors \
  --flux-klein-convrot-hq --flux-klein-precision int8 \
  --flux-klein-policy flux2_klein_9b_int8_convrot_hq.json \
  --flux-klein-scale-search absmax

# Compact measured route: packed group-16 W4A8 plus sensitive W8 projections.
ctq -i flux-2-klein-base-9b.safetensors \
  -o flux-2-klein-base-9b-int4-convrot-hq.safetensors \
  --flux-klein-convrot-hq --flux-klein-precision int4 \
  --flux-klein-policy flux2_klein_9b_int4_convrot_hq.json \
  --flux-klein-int4-layout w4a8 --flux-klein-int4-group-size 16 \
  --flux-klein-scale-search absmax
```

The shipped Musubi GUI supplies the policy paths automatically. The INT4 label refers to packed four-bit **weights**; its native `asym_w4a8_int8` runtime uses INT8 activations. See [FLUX2_KLEIN_CONVROT_RESEARCH.md](FLUX2_KLEIN_CONVROT_RESEARCH.md) for the sensitivity workflow, exact measured tradeoffs, rejected candidates, and reproducibility notes.

## Use In Code As Module

```bash
# Example modular usage of INT8 Row-Wise quantization of Flux2 Klein 9B
from convert_to_quant import quantize

quantize(
    input="./flux-2-klein-9b.safetensors",
    output="./flux-2-klein-9b-int8mixedrow.safetensors",
    comfy_quant=True,
    save_quant_metadata=True,
    verbose="VERBOSE",
    low_memory=True,
    int8=True,
    scaling_mode="row",
    flux2=True,
    simple=True,
    calib_samples=8192
)
```

Load the output `.safetensors` file in ComfyUI like any other model.

---

## Supported Quantization Formats

| Format | CLI Flag | Hardware | Optimization |
|--------|----------|----------|--------------|
| **FP8 (E4M3)** | *(default)* | Ada/Hopper+ | Learned Rounding (SVD) |
| **INT8 Block-wise**| `--int8` | QuantOps runtime | Learned Rounding (SVD) |
| **INT8 Tensor-wise**| `--int8 --scaling_mode tensor` | Turing+ runtime | Native `_scaled_mm` path |
| **INT8 ConvRot**| `--int8 --scaling_mode row --convrot --convrot-group-size 256` | Turing+ runtime | Native row-wise layout with Hadamard rotation |
| **Packed W4A8 ConvRot (Klein HQ)** | `--flux-klein-convrot-hq --flux-klein-precision int4 --flux-klein-int4-layout w4a8` | Current ComfyUI/comfy-kitchen | Grouped four-bit weights, INT8 activations, exact mixed policy |
| **W6A8 ConvRot (6-bit)** | `--w6a8` | ComfyUI with comfy-kitchen 0.2.45 | Grouped six-bit weights, INT8 activations |
| **W4A4 ConvRot (4-bit)** | `--int4` | ComfyUI with comfy-kitchen 0.2.45 | Row-wise four-bit weights and activations; smallest and least accurate |
| **NVFP4 (4-bit)** | `--nvfp4` | Blackwell | Dual-scale optimization |
| **MXFP8** | `--mxfp8` | Blackwell | Microscaling (E8M0) |

### INT8 ConvRot

Learned/AdaRound row-wise INT8 ConvRot:

```bash
ctq -i model.safetensors -o model-int8-convrot.safetensors --comfy_quant --save-quant-metadata --int8 --scaling-mode row --convrot --convrot-group-size 256
```

Add `--simple` to use direct row-wise INT8 quantization without learned/AdaRound optimization:

```bash
ctq -i model.safetensors -o model-int8-convrot-simple.safetensors --comfy_quant --save-quant-metadata --int8 --scaling-mode row --convrot --convrot-group-size 256 --simple
```

Group 256 remains the default when it divides the layer input width. Primary
INT8 ConvRot layers otherwise use regular group 64 when compatible, including
widths such as 2688.

### W6A8 and W4A4 ConvRot

Both store fewer bits per weight than INT8 and need a ComfyUI whose requirements pin comfy-kitchen 0.2.45 or newer.

```bash
# 6-bit weights, INT8 activations: 25% smaller than INT8
ctq -i model.safetensors -o model-w6a8.safetensors --w6a8 --comfy_quant --save-quant-metadata --simple --low-memory

# 4-bit weights and activations: half the size of INT8
ctq -i model.safetensors -o model-w4a4.safetensors --int4 --comfy_quant --save-quant-metadata --simple --low-memory
```

W6A8 needs layer widths divisible by 256; other widths divisible by 64 become INT8 ConvRot with group 64, and the rest stay
unquantized. W4A4 needs widths divisible by 64. Leave out `--simple` for learned rounding.

### Memory control

Large 2D layers are processed in chunks of rows (4,194,304 weights at a time by default), which lowers the VRAM peak.

| Flag | Effect |
|------|--------|
| `--low-memory` | Stream tensors from the file and keep finished chunks in RAM instead of VRAM |
| `--chunk-budget N` | Weights per chunk; smaller uses less VRAM, 0 turns chunking off |
| `--row-chunk-size N` | Fixed number of rows per chunk |
| `--no-row-chunking` | Whole layers at once |
| `--no-chunk-empty-cache` | Keep the CUDA cache between chunks (faster, higher peak) |
| `--oom-cpu-fallback` | Finish a layer on the CPU when FP8 / INT8 learned rounding runs out of VRAM after its retries; `--oom-fallback-simple` makes that step fast |

For a deep dive into how these formats work, see **[FORMATS.md](docs/FORMATS.md)**.

---

## Model-Specific Presets

| Model | Flag | Notes |
|-------|------|-------|
| Flux.1 | `--flux1` | Keep modulation/guidance/time/final/input layers high-precision |
| Flux.2 | `--flux2` | Keep modulation/guidance/time/final high-precision |
| FLUX.2 Klein | `--flux_klein` | Flux-sensitive layers without guidance input |
| ERNIE Image | `--ernie_image` | Protect author-recommended time/AdaLN/boundary/projection layers |
| Gemma 4 | `--gemma4` | Protect embeddings, K/V, audio, vision, and multimodal projectors |
| Qwen VLM (Qwen3.5+) | `--qwen_vlm` (`--qwen35` alias) | Protect dynamic language boundaries, embeddings, MTP, and the complete visual stack |
| Boogu | `--boogu` | Protect embeddings and norm projections |
| LTX 2 / 2.3 | `--ltxv2`, `--ltx2`, `--ltx2_3` | Protect boundary blocks, connectors, VAE, and vocoder |
| T5-XXL | `--t5xxl` | Decoder removed |
| Hunyuan Video| `--hunyuan`| Attention norms excluded |
| WAN Video | `--wan` | Time embeddings excluded |
| MiniMax H3 | `--minimaxh3` | Patch, conditioning, final, time, and token-refiner layers kept high-precision; files with folded rank-8 AdaLN layers are recognized and those layers stay unquantized |
| Newer image models | `--moss_image`, `--fibo2`, `--mage_flow`, `--hidream_o1`, `--pan2`, `--pixeldit`, `--ming_image` | Embedders, modulation, and final layers kept high-precision |
| Other | `--seedvr2`, `--minimax_music3`, `--direct3d`, `--trellis2`, `--umt5`, `--wevisone_vl` | Input, time, and output layers (or norms and embeddings) kept high-precision |

*(See `--help-filters` for a full list of presets)*

---

## Key Features

- **Learned Rounding**: SVD-based optimization minimizes quantization error.
- **Bias Correction**: Automatic bias adjustment using synthetic calibration data.
- **Lower INT8 Peak Memory**: In-place learned-rounding finalization avoids a second full-size float working tensor.
- **Model-Specific Support**: Exclusion lists for sensitive layers (norms, embeddings).
- **Three-Tier Quantization**: Mix different formats per layer using `--custom-layers`.

---

## Advanced Usage

### Exclude Layer Option
Define specific excluded layers with regex patterns for models with no exclusion preset(This is just example):
```bash
ctq -i model.safetensors --exclude-layers "(double_blocks.[01]|final_layer|txt_attn.proj)" --comfy_quant
```

Excluded layers win over `--custom-layers`. Weights left out by `--exclude-layers` or a model preset keep the source dtype.

### Different formats per layer
`--layer-config` takes a JSON file of layer-name patterns. Besides the FP8 and INT8 formats it accepts `mxfp8`, `nvfp4`,
`w6a8_int8` and `convrot_w4a4`, and INT8 rows can use ConvRot:
```json
{
  "attn[.]to_(q|k|v)$": {"format": "int8_tensorwise", "scaling_mode": "row", "convrot": true, "convrot_group_size": 256},
  "ff[.]net": {"format": "w6a8_int8"},
  "final_layer": {"skip": true}
}
```

### Scaling Modes
```bash
# Block-wise scaling for better accuracy
ctq -i model.safetensors --scaling-mode block --block_size 64 --comfy_quant
```

---

## Acknowledgements

Special thanks to:
- [Clybius](https://github.com/Clybius) – For [Learned-Rounding](https://github.com/Clybius/Learned-Rounding) inspiration.
- [lyogavin](https://github.com/lyogavin) – For ComfyUI `int8_blockwise` support.

---

## License

MIT License
