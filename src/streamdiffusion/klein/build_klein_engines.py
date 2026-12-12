"""Build FLUX.2-klein TRT engines from the exported ONNX.

bf16 engines for the correctness gate; the transformer also gets an FP8 build path (--fp8) once bf16
validates. Dynamic shape profiles: batch 1, Lp in [LP, 2*LP] (single latent .. +ref tokens),
Lt fixed. The wide Lp range gives the variable-query-length the spatial-KV-cache needs.
Geometry comes from KLEIN_WIDTH/KLEIN_HEIGHT/KLEIN_TEXT_LEN (default 320x576, Lt 512).

Driven by train-lora.py --type klein; standalone use needs only the project venv.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import tensorrt as trt

# Path overrides (env) for train-lora-daydream.py --type klein; standalone use unchanged.
ONNX = Path(os.environ.get("KLEIN_ONNX_DIR", "./onnx-klein"))
ENG = Path(os.environ.get("KLEIN_ENGINE_DIR", "./engine-klein"))
ENG.mkdir(parents=True, exist_ok=True)

# Geometry: same env contract as export_klein.py, so the profiles always match the traced graph.
W = int(os.environ.get("KLEIN_WIDTH", "320"))
H = int(os.environ.get("KLEIN_HEIGHT", "576"))
LT = int(os.environ.get("KLEIN_TEXT_LEN", "512"))
LAT_H, LAT_W = H // 8, W // 8
LP = (LAT_H // 2) * (LAT_W // 2)

LOG = trt.Logger(trt.Logger.INFO)
STREAMING = os.environ.get("KLEIN_WEIGHT_STREAMING", "0") == "1"  # transformer + Qwen encoder


def _apply_hw_compat(config):
    """Apply TensorRT hardware-compatibility from the KLEIN_HW_COMPAT env (none|ampere_plus|same_cc).
    Portable engines run across GPU archs at ~5-15% inference cost. Default none = build-GPU only.
    Shared by build_one_fp8.py via import."""
    hc = os.environ.get("KLEIN_HW_COMPAT", "none").lower()
    lvl = None
    if hc in ("ampere_plus", "ampere", "amperePlus".lower()):
        lvl = trt.HardwareCompatibilityLevel.AMPERE_PLUS
    elif hc in ("same_cc", "same_compute_capability", "same"):
        lvl = trt.HardwareCompatibilityLevel.SAME_COMPUTE_CAPABILITY
    elif hc not in ("none", ""):
        print(f"[W] unknown KLEIN_HW_COMPAT '{hc}', using NONE")
    if lvl is not None:
        config.hardware_compatibility_level = lvl
        print(f"[I] klein TRT hardware compatibility: {hc} (PORTABLE; ~5-15% slower, larger)")


def build(onnx_path, engine_path, profiles, bf16=True, fp8=False, workspace_gb=12, streaming=False):
    builder = trt.Builder(LOG)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, LOG)
    print(f"parsing {onnx_path} ...")
    with open(onnx_path, "rb") as f:
        ok = parser.parse(f.read(), path=str(onnx_path))
    if not ok:
        for i in range(parser.num_errors):
            print("PARSE ERR:", parser.get_error(i))
        raise RuntimeError("onnx parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    _apply_hw_compat(config)  # KLEIN_HW_COMPAT env: none|ampere_plus|same_cc (portable engines)
    if streaming:
        # Weights may then stay on the host and stream in per run: a GPU smaller than the plan can run it.
        config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
    # strongly-typed network: dtypes come from the ONNX graph; bf16/fp8 are intrinsic.
    profile = builder.create_optimization_profile()
    for name, (mn, opt, mx) in (profiles(network) if callable(profiles) else profiles).items():
        profile.set_shape(name, mn, opt, mx)
    config.add_optimization_profile(profile)

    print(f"building engine -> {engine_path} (this can take a while)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("engine build returned None")
    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"WROTE {engine_path}  ({os.path.getsize(engine_path)/1e6:.0f} MB)")


def transformer_profile(network):
    # Use the ONNX context width: 3 x Qwen hidden size, not a property of the resolution.
    inputs = {network.get_input(i).name: network.get_input(i) for i in range(network.num_inputs)}
    context_dim = inputs["encoder_hidden_states"].shape[-1]
    if context_dim <= 0:
        raise ValueError("encoder_hidden_states needs a static context width")
    return {
        "hidden_states": ((1, LP, 128), (1, 2 * LP, 128), (1, 2 * LP, 128)),
        "encoder_hidden_states": ((1, LT, context_dim),) * 3,
        "timestep": ((1,), (1,), (1,)),
        "img_ids": ((1, LP, 4), (1, 2 * LP, 4), (1, 2 * LP, 4)),
        "txt_ids": ((1, LT, 4), (1, LT, 4), (1, LT, 4)),
    }


def build_transformer():
    build(ONNX / "transformer_dynseq/model.onnx", ENG / "transformer_bf16.plan",
          transformer_profile, workspace_gb=14, streaming=STREAMING)


def build_qwen():
    profiles = {
        "input_ids": ((1, LT), (1, LT), (1, LT)),
        "attention_mask": ((1, LT), (1, LT), (1, LT)),
    }
    build(ONNX / "qwen3_encoder/model_fixed.onnx", ENG / "qwen3_encoder_bf16.plan", profiles, workspace_gb=10,
          streaming=STREAMING)


def build_vae_decoder():
    profiles = {"latent": ((1, 32, LAT_H, LAT_W),) * 3}
    build(ONNX / "vae_decoder/model.onnx", ENG / "vae_decoder_bf16.plan", profiles, workspace_gb=8)


def build_vae_encoder():
    profiles = {"image": ((1, 3, H, W),) * 3}
    build(ONNX / "vae_encoder/model.onnx", ENG / "vae_encoder_bf16.plan", profiles, workspace_gb=8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all",
                    choices=["all", "transformer", "qwen", "vae_decoder", "vae_encoder"])
    a = ap.parse_args()
    if a.which in ("all", "vae_decoder"):
        build_vae_decoder()
    if a.which in ("all", "vae_encoder"):
        build_vae_encoder()
    if a.which in ("all", "transformer"):
        build_transformer()
    if a.which in ("all", "qwen"):
        build_qwen()
    print("ALL DONE")
