"""--exclude-layers wins over --custom-layers (upstream 3d9b818, v1.4.1): the quantizer GUI passes both, and a layer
matched by both stayed quantized before."""

import torch
from safetensors.torch import load_file, save_file

from convert_to_quant.formats.fp8_conversion import convert_to_fp8_scaled


def test_exclude_layers_overrides_custom_layers(tmp_path):
    source, target = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    torch.manual_seed(17)
    save_file(
        {
            "blocks.0.adaln_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
            "blocks.0.attn.out_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        },
        str(source),
    )
    convert_to_fp8_scaled(
        input_file=str(source),
        output_file=str(target),
        comfy_quant=True,
        filter_flags={},
        calib_samples=100,
        seed=42,
        no_learned_rounding=True,
        custom_layers=r"(blocks[.]0[.])",
        custom_type="fp8",
        exclude_layers="(adaln)",
        device="cpu",
    )
    out = load_file(str(target))
    assert "blocks.0.adaln_proj.comfy_quant" not in out
    assert out["blocks.0.adaln_proj.weight"].dtype == torch.bfloat16
    assert "blocks.0.attn.out_proj.comfy_quant" in out
    assert out["blocks.0.attn.out_proj.weight"].dtype == torch.float8_e4m3fn
