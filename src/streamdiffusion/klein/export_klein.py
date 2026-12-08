"""FLUX.2-klein ONNX export.

Exports three ONNX graphs from diffusers Flux2 modules (option (b): direct torch.onnx export — chosen
over extending demoDiffusion because Flux2 is a brand-new arch with no demo pipeline, and direct export
lets us pin the exact C++ I/O contract):

  transformer : hidden_states[B,Lp,128] bf16, encoder_hidden_states[B,Lt,3*QwenWidth] bf16, timestep[B] fp32,
                img_ids[B,Lp,4] fp32, txt_ids[B,Lt,4] fp32  ->  velocity[B,Lp,128] bf16
                (NO pooled, NO guidance. kv_cache=None.)
  vae_decoder : latent[B,32,h,w] bf16 -> image[B,3,H,W] bf16
  vae_encoder : image[B,3,H,W] bf16 -> latent_dist mean[B,32,h,w] bf16
  qwen3_encoder : concatenated hidden layers (9,18,27), bf16

The transformer is exported in bf16 (TRT will quantize to FP8 in a later build step via modelopt, OR
we build bf16 first for the correctness gate). VAE in bf16. Qwen in bf16.

Driven by train-lora.py --type klein, which sets the KLEIN_* paths and geometry. Standalone use
needs nothing but the project venv (`uv run python ...`): the diffusers fork that carries Flux2 is
a pinned dependency, not a side-loaded checkout.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import torch
import torch.nn.functional as F


def _rms_norm_decomposed(x, normalized_shape, weight=None, eps=None):
    """Manual RMSNorm so the ONNX exporter doesn't hit aten::rms_norm (unsupported in opset 20)."""
    if eps is None:
        eps = torch.finfo(x.dtype).eps
    dims = tuple(range(-len(normalized_shape), 0))
    variance = x.to(torch.float32).pow(2).mean(dim=dims, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x.to(weight.dtype) if weight is not None else x
    if weight is not None:
        x = x * weight
    return x


# Patch BEFORE any model import builds graphs.
F.rms_norm = _rms_norm_decomposed
torch.rms_norm = _rms_norm_decomposed
torch.nn.functional.rms_norm = _rms_norm_decomposed

# Path overrides (env) so train-lora-daydream.py --type klein can drive this without editing the script.
import os as _os


def _resolve_klein_model_dir():
    """Locate the FLUX.2-klein-4B snapshot. Honors KLEIN_MODEL_DIR, else looks it up in the HF cache
    (HF_HOME or the default ~/.cache/huggingface)."""
    explicit = _os.environ.get("KLEIN_MODEL_DIR")
    if explicit:
        return explicit
    hub = _os.path.join(_os.environ.get("HF_HOME", _os.path.expanduser("~/.cache/huggingface")), "hub")
    cands = glob.glob(_os.path.join(hub, "models--black-forest-labs--FLUX.2-klein-4B", "snapshots", "*"))
    if not cands:
        raise RuntimeError(
            "FLUX.2-klein-4B not found; set KLEIN_MODEL_DIR or download into the HF cache (HF_HOME)."
        )
    return cands[0]


KLEIN = _resolve_klein_model_dir()
OUT = Path(_os.environ.get("KLEIN_ONNX_DIR", "./onnx-klein"))
OUT.mkdir(parents=True, exist_ok=True)

# Default 320x576: latent 36x20 = 720 tokens (H/16, W/16). VAE latent 32ch at 72x40 (H/8,W/8).
# KLEIN_WIDTH/KLEIN_HEIGHT/KLEIN_TEXT_LEN keep this in step with build_klein_engines.py,
# fix_klein_dynamic_seq.py and make_klein_calib.py, which all have to agree on Lp and Lt.
W = int(_os.environ.get("KLEIN_WIDTH", "320"))
H = int(_os.environ.get("KLEIN_HEIGHT", "576"))
if W % 16 or H % 16:
    raise SystemExit(f"klein resolution must be a multiple of 16 (got {W}x{H})")
LAT_H, LAT_W = H // 8, W // 8        # vae latent spatial, 32ch
TOK_H, TOK_W = LAT_H // 2, LAT_W // 2  # after 2x2 patchify
LP = TOK_H * TOK_W
LT = int(_os.environ.get("KLEIN_TEXT_LEN", "512"))  # qwen seq
print(f"[klein] export geometry {W}x{H} -> latent {LAT_W}x{LAT_H}, Lp={LP}, Lt={LT}")
# ONNX tracing does not need CUDA. Use host RAM when the tracer cannot coexist with 9B
# weights in VRAM; calibration and the TensorRT build still run on the target GPU.
DEV = os.environ.get("KLEIN_ONNX_DEVICE", "cuda")
DT = torch.bfloat16


class TransformerWrapper(torch.nn.Module):
    """Fixes guidance=None / kv_cache=None, returns the velocity tensor only."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids):
        out = self.model(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=None,
            joint_attention_kwargs=None,
            return_dict=False,
            kv_cache=None,
            kv_cache_mode=None,
            num_ref_tokens=0,
        )
        return out[0]


def export_transformer():
    from diffusers import Flux2Transformer2DModel
    print("loading transformer...")
    m = Flux2Transformer2DModel.from_pretrained(KLEIN, subfolder="transformer", torch_dtype=DT).to(DEV).eval()
    w = TransformerWrapper(m).eval()

    trace_lp = int(_os.environ.get("KLEIN_TRACE_LP", LP))
    hs = torch.randn(1, trace_lp, 128, dtype=DT, device=DEV)
    ehs = torch.randn(1, LT, m.config.joint_attention_dim, dtype=DT, device=DEV)
    ts = torch.tensor([1.0], dtype=torch.float32, device=DEV)
    img_ids = torch.zeros(1, trace_lp, 4, dtype=torch.float32, device=DEV)
    txt_ids = torch.zeros(1, LT, 4, dtype=torch.float32, device=DEV)

    with torch.no_grad():
        v = w(hs, ehs, ts, img_ids, txt_ids)
    print("transformer test forward out:", v.shape, v.dtype, "std", float(v.float().std()))

    dst = OUT / "transformer"
    dst.mkdir(parents=True, exist_ok=True)
    path = dst / "model.onnx"
    print("exporting transformer ONNX (external data)...")
    torch.onnx.export(
        w, (hs, ehs, ts, img_ids, txt_ids), str(path),
        input_names=["hidden_states", "encoder_hidden_states", "timestep", "img_ids", "txt_ids"],
        output_names=["velocity"],
        dynamic_axes={
            "hidden_states": {0: "B", 1: "Lp"},
            "encoder_hidden_states": {0: "B", 1: "Lt"},
            "timestep": {0: "B"},
            "img_ids": {0: "B", 1: "Lp"},
            "txt_ids": {0: "B", 1: "Lt"},
            "velocity": {0: "B", 1: "Lp"},
        },
        opset_version=20, do_constant_folding=False, dynamo=False,
    )
    print("transformer ONNX ->", path)


class VaeDecoderWrapper(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latent):
        return self.vae.decode(latent, return_dict=False)[0]


class VaeEncoderWrapper(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, image):
        # mean of the latent dist (argmax/deterministic mode used by the pipeline)
        posterior = self.vae.encode(image).latent_dist
        return posterior.mode()


def export_vae():
    from diffusers import AutoencoderKLFlux2
    print("loading vae...")
    vae = AutoencoderKLFlux2.from_pretrained(KLEIN, subfolder="vae", torch_dtype=DT).to(DEV).eval()

    # The VAE graph has dynamic spatial axes. Tracing a 2K frame retains tens of GB of
    # activations for no benefit; the TRT builder sets the actual bundle geometry.
    trace_h, trace_w = min(H, 512), min(W, 512)
    dec = VaeDecoderWrapper(vae).eval()
    lat = torch.randn(1, 32, trace_h // 8, trace_w // 8, dtype=DT, device=DEV)
    ddst = OUT / "vae_decoder"
    ddst.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        dec, (lat,), str(ddst / "model.onnx"),
        input_names=["latent"], output_names=["image"],
        dynamic_axes={"latent": {0: "B", 2: "h", 3: "w"}, "image": {0: "B", 2: "H", 3: "W"}},
        opset_version=20, do_constant_folding=False, dynamo=False,
    )
    print("vae_decoder ONNX done")

    # encoder: image [B,3,H,W] -> latent mean [B,32,LAT_H,LAT_W]
    enc = VaeEncoderWrapper(vae).eval()
    im = torch.randn(1, 3, trace_h, trace_w, dtype=DT, device=DEV)
    edst = OUT / "vae_encoder"
    edst.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        enc, (im,), str(edst / "model.onnx"),
        input_names=["image"], output_names=["latent"],
        dynamic_axes={"image": {0: "B", 2: "H", 3: "W"}, "latent": {0: "B", 2: "h", 3: "w"}},
        opset_version=20, do_constant_folding=False, dynamo=False,
    )
    print("vae_encoder ONNX done")


class Qwen3Wrapper(torch.nn.Module):
    """Concatenate the same three hidden layers as Flux2KleinPipeline.encode_prompt."""
    LAYERS = (9, 18, 27)

    def __init__(self, te):
        super().__init__()
        self.te = te

    def forward(self, input_ids, attention_mask):
        out = self.te(input_ids=input_ids, attention_mask=attention_mask,
                      output_hidden_states=True, use_cache=False)
        return torch.cat([out.hidden_states[k] for k in self.LAYERS], dim=-1)


def export_qwen():
    from transformers import Qwen3ForCausalLM
    print("loading qwen3...")
    # attn_implementation="eager": force the plain additive-mask attention path. The SDPA/flash mask
    # builders (transformers >=4.56 use torch.vmap; >=5.x use a fused mask) either (a) can't be traced
    # by the legacy TorchScript ONNX exporter (RuntimeError: unordered_map::at on vmap) or (b) bake a
    # mask that yields NaN through the bf16 TRT engine. Eager masking exports cleanly and stays finite.
    te = Qwen3ForCausalLM.from_pretrained(KLEIN, subfolder="text_encoder", torch_dtype=DT,
                                          attn_implementation="eager").to(DEV).eval()
    # Only hidden states enter the DiT; don't evaluate the causal LM vocabulary projection.
    w = Qwen3Wrapper(te.model).eval()
    ids = torch.ones(1, LT, dtype=torch.int64, device=DEV)
    mask = torch.ones(1, LT, dtype=torch.int64, device=DEV)
    with torch.no_grad():
        e = w(ids, mask)
    print("qwen test:", e.shape, e.dtype, "std", float(e.float().std()))
    qdst = OUT / "qwen3_encoder"
    qdst.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        w, (ids, mask), str(qdst / "model.onnx"),
        input_names=["input_ids", "attention_mask"], output_names=["encoder_hidden_states"],
        dynamic_axes={"input_ids": {0: "B", 1: "Lt"}, "attention_mask": {0: "B", 1: "Lt"},
                      "encoder_hidden_states": {0: "B", 1: "Lt"}},
        opset_version=20, do_constant_folding=False, dynamo=False,
    )
    print("qwen3_encoder ONNX done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all", choices=["all", "transformer", "vae", "qwen"])
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.which in ("all", "transformer"):
        export_transformer()
    if a.which in ("all", "vae"):
        export_vae()
    if a.which in ("all", "qwen"):
        export_qwen()
    print("DONE")
