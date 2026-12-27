"""Edge cases of the ConvRot formats: all-zero weights, unsuitable widths, header against .comfy_quant, dry-run routes."""

import importlib
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from convert_to_quant.cli.main import get_parser, run_conversion
from convert_to_quant.converters.int4_converter import INT4Converter
from convert_to_quant.converters.learned_rounding import LearnedRoundingConverter
from convert_to_quant.converters.w6a8_converter import W6A8Converter
from convert_to_quant.utils.convrot import (
    _w6a8_grid_levels,
    dequantize_int4_rowwise,
    dequantize_w6a8_rotated,
    quantize_w6a8_grouped,
    supports_int4_convrot,
)
from convert_to_quant.utils.tensor_utils import tensor_to_dict


def _convert(tmp_path, tensors, *flags):
    source, output = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    save_file(tensors, str(source))
    parser = get_parser()
    run_conversion(
        parser.parse_args(
            [
                "-i", str(source), "-o", str(output), "--comfy_quant", "--save-quant-metadata", "--simple", "--manual_seed", "1",
                "--calib_samples", "16", "--device", "cpu", *flags
            ]
        ), parser
    )
    with safe_open(str(output), framework="pt") as handle:
        header = json.loads((handle.metadata() or {}).get("_quantization_metadata", '{"layers": {}}'))["layers"]
    return load_file(str(output)), header


def _assert_header_matches_tensors(out, header):
    """ComfyUI overwrites .comfy_quant with the header's entry, so both must describe the layer alike."""
    layers = {key[:-len(".comfy_quant")] for key in out if key.endswith(".comfy_quant")}
    assert layers and layers == set(header)
    for layer in layers:
        config = tensor_to_dict(out[f"{layer}.comfy_quant"])
        for name in ("format", "convrot", "convrot_groupsize", "group_size"):
            assert config.get(name) == header[layer].get(name), (layer, name)


@pytest.mark.parametrize("mode,expected", [("row", (4, 1)), ("tensor", ())])
def test_int8_zero_weight_keeps_the_scale_shape_of_its_mode(mode, expected):
    converter = LearnedRoundingConverter(
        target_format="int8", scaling_mode=mode, convrot=mode == "row", no_learned_rounding=True, device="cpu"
    )
    qdata, scale, dequantized, *_ = converter.convert(torch.zeros(4, 256))
    assert tuple(scale.shape) == expected
    assert torch.count_nonzero(qdata) == 0 and torch.count_nonzero(dequantized) == 0


def test_w6a8_zero_weight_decodes_to_zero():
    converter = W6A8Converter(device="cpu", no_learned_rounding=True)
    packed, s_rel, s_channel, dequantized, _ = converter.convert(torch.zeros(4, 256))
    assert torch.count_nonzero(dequantize_w6a8_rotated(packed, s_rel, s_channel)) == 0
    assert torch.count_nonzero(dequantized) == 0


def test_int4_zero_weight_reports_its_own_group():
    converter = INT4Converter(device="cpu", convrot_group_size=256, dynamic_convrot=False)
    converter.convert(torch.randn(4, 256))
    assert converter.last_group_size == 256
    packed, scale, _, _ = converter.convert(torch.zeros(4, 320))
    assert converter.last_group_size == 64
    assert torch.count_nonzero(dequantize_int4_rowwise(packed, scale)) == 0


def test_w6a8_level_search_equals_counting_the_levels_below():
    torch.manual_seed(3)
    weight = torch.randn(8, 256) * 0.1
    _, s_rel, s_channel = quantize_w6a8_grouped(weight, group_size=16)
    levels = _w6a8_grid_levels(torch.arange(-31, 32, dtype=torch.float32), s_rel)
    target = (weight / s_channel.view(-1, 1)).view(8, 16, 16)
    target[0, 0, :4] = levels[0, 0, [0, 5, 31, 62]]  # exactly on a level
    counted = (target.unsqueeze(-1) >= levels.unsqueeze(-2)).sum(dim=-1)
    assert torch.equal(torch.searchsorted(levels.contiguous(), target.contiguous(), right=True), counted)


@pytest.mark.parametrize("schedule", ["adaptive", "exponential", "plateau"])
def test_w6a8_learning_rate_follows_every_schedule(schedule, monkeypatch):
    rates = []
    original = torch.optim.AdamW.step

    def step(self, *args, **kwargs):
        rates.append(self.param_groups[0]["lr"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    torch.manual_seed(5)
    converter = W6A8Converter(
        device="cpu", no_learned_rounding=False, optimizer="adamw", num_iter=40, lr=5.0, lr_schedule=schedule, lr_gamma=0.9
    )
    converter.convert(torch.randn(8, 256), calibration_data=torch.randn(16, 256), has_bias=False)
    assert len(set(rates)) > 1


@pytest.mark.parametrize("mixed", [False, True])
def test_int4_header_groups_and_unsuitable_widths(tmp_path, mixed):
    tensors = {
        "a.weight": torch.randn(8, 256),
        "b.weight": torch.randn(8, 320),
        "c.weight": torch.randn(8, 1024),
        "narrow.weight": torch.randn(8, 48),
        "other.weight": torch.randn(8, 256),
    }
    flags = ("--custom-layers", "^other", "--custom-type", "int8", "--custom-scaling-mode", "row") if mixed else ()
    out, header = _convert(tmp_path, tensors, "--int4", *flags)
    _assert_header_matches_tensors(out, header)
    assert header["a"]["format"] == header["b"]["format"] == "convrot_w4a4"
    assert header["b"]["convrot_groupsize"] == 64
    assert out["b.weight"].shape == (8, 160)
    assert "narrow" not in header and out["narrow.weight"].shape == (8, 48) and out["narrow.weight"].is_floating_point()
    assert header["other"]["format"] == ("int8_tensorwise" if mixed else "convrot_w4a4")
    assert not supports_int4_convrot(48) and supports_int4_convrot(320)


@pytest.mark.parametrize("mixed", [False, True])
def test_w6a8_header_matches_tensors_with_the_group64_route(tmp_path, mixed):
    tensors = {
        "a.weight": torch.randn(8, 256),
        "b.weight": torch.randn(8, 320),
        "zero.weight": torch.zeros(8, 512),
        "narrow.weight": torch.randn(8, 48),
        "other.weight": torch.randn(8, 256),
    }
    flags = ("--custom-layers", "^other", "--custom-type", "int8", "--custom-scaling-mode", "row") if mixed else ()
    out, header = _convert(tmp_path, tensors, "--w6a8", *flags)
    _assert_header_matches_tensors(out, header)
    assert header["a"]["format"] == header["zero"]["format"] == "w6a8_int8"
    assert header["b"]["format"] == "int8_tensorwise" and header["b"]["convrot_groupsize"] == 64
    assert "narrow" not in header


def _dry_run(tmp_path, capsys, tensors, *flags):
    source = tmp_path / "model.safetensors"
    save_file(tensors, str(source))
    parser = get_parser()
    run_conversion(parser.parse_args(["-i", str(source), "--dry-run", *flags]), parser)
    routes = {}
    for line in capsys.readouterr().out.splitlines():
        if line.startswith("[") and " -> " in line:
            left, route = line.split(" -> ")
            routes[left.split("] ")[1].split(" [")[0]] = route
    return routes


def test_dry_run_names_the_routes_the_conversion_takes(tmp_path, capsys):
    tensors = {"a.weight": torch.zeros(8, 256), "b.weight": torch.zeros(8, 320), "c.weight": torch.zeros(8, 48)}
    assert _dry_run(tmp_path, capsys, tensors, "--int4") == {
        "a.weight": "primary:int4", "b.weight": "primary:int4", "c.weight": "skip:width not divisible by 64"
    }
    routes = _dry_run(tmp_path, capsys, tensors, "--w6a8")
    assert routes["a.weight"] == "primary:w6a8"
    assert routes["b.weight"].startswith("primary:int8 (ConvRot 64")
    assert routes["c.weight"] == "skip:width not divisible by 64"
    routes = _dry_run(
        tmp_path, capsys, tensors, "--int8", "--custom-layers", "a|b", "--custom-type", "fp8", "--exclude-layers", "^a"
    )
    assert routes["a.weight"] == "skip:--exclude-layers" and routes["b.weight"] == "custom:fp8"


def test_dry_run_keeps_the_folded_h3_layers(tmp_path, capsys):
    tensors = {"blocks.0.adaln_proj.weight": torch.zeros(64, 8), "blocks.0.attn.to_q.weight": torch.zeros(64, 256)}
    routes = _dry_run(tmp_path, capsys, tensors, "--int8", "--minimaxh3")
    assert routes["blocks.0.adaln_proj.weight"].startswith("skip:")
    assert routes["blocks.0.attn.to_q.weight"] == "primary:int8"


def test_activation_calibration_module_is_importable():
    module = importlib.import_module("convert_to_quant.calibrate_activation_scales")
    assert module is not None


@pytest.mark.parametrize("primary_group", ["16", "64"])
@pytest.mark.parametrize("secondary,expected", [("w6a8", ("w6a8_int8", 256)), ("int4", ("convrot_w4a4", 64))])
@pytest.mark.parametrize("route", ["custom", "fallback", "layer_config"])
def test_secondary_convrot_formats_ignore_the_primary_group(tmp_path, primary_group, secondary, expected, route):
    tensors = {"a.weight": torch.randn(8, 256), "other.weight": torch.randn(8, 256)}
    if route == "custom":
        flags = ["--custom-layers", "^other", "--custom-type", secondary]
    elif route == "fallback":
        flags = ["--exclude-layers", "^other", "--fallback", secondary]
    else:
        config = tmp_path / "layers.json"
        config.write_text(json.dumps({"^other": {"format": expected[0]}}), encoding="utf-8")
        flags = ["--layer-config", str(config)]
    out, header = _convert(
        tmp_path, tensors, "--int8", "--scaling_mode", "row", "--convrot", "--convrot-group-size", primary_group,
        "--block_size", "128", *flags
    )
    _assert_header_matches_tensors(out, header)
    if secondary == "w6a8":
        assert header["other"]["group_size"] == 16
    assert (header["other"]["format"], header["other"]["convrot_groupsize"]) == expected
    assert header["a"]["convrot_groupsize"] == int(primary_group)
