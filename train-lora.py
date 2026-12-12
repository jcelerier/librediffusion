"""train-lora.py ported to the daydream fork's export API.

This is the NEW exporter, kept SIDE-BY-SIDE with the original `train-lora.orig.py` (which used the
old `accelerate_with_tensorrt`, removed in daydream) so the two can be compared.

Goal: produce the SAME engine set the C++ engine (score-addon-librediffusion) loads:
    <out>/unet.engine
    <out>/vae_encoder.engine
    <out>/vae_decoder.engine
    <out>/clip.engine
    <out>/clip2.engine        (SDXL only)

Key divergence handled here: daydream's EngineManager does NOT build a CLIP engine (it runs the text
encoder in PyTorch). But the C++ side REQUIRES clip.engine (LibreDiffusion.cpp:515). So we build CLIP
ourselves via daydream's EngineBuilder + the CLIP model spec (a local compile_clip ported from the
original), while UNet + VAE encoder/decoder use daydream's compile_* directly.

Usage (mirrors the original):
    source env.sh
    uv run python train-lora-daydream.py --type sd15 --model SimianLuo/LCM_Dreamshaper_v7 --output ./engines
    uv run python train-lora-daydream.py --type sdxl --model stabilityai/stable-diffusion-xl-base-1.0 \
        --lora latent-consistency/lcm-lora-sdxl --output ./engines_sdxl
"""

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "src"))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from diffusers import AutoencoderTiny, StableDiffusionPipeline, StableDiffusionXLPipeline

from streamdiffusion import StreamDiffusion
from streamdiffusion.acceleration.tensorrt import (
    TorchVAEEncoder,
    compile_controlnet,
    compile_unet,
    compile_vae_decoder,
    compile_vae_encoder,
)
from streamdiffusion.acceleration.tensorrt.builder import EngineBuilder, create_onnx_path
from streamdiffusion.acceleration.tensorrt.export_wrappers.unet_unified_export import UnifiedExportWrapper
from streamdiffusion.acceleration.tensorrt.export_wrappers.unet_controlnet_export import (
    ControlNetUNetExportWrapper,
)
from streamdiffusion.acceleration.tensorrt.models.controlnet_models import create_controlnet_model

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
from streamdiffusion.acceleration.tensorrt.models.models import (
    CLIP, CLIPSDXLPooled, VAE, UNet, VAEEncoder, SDXLUNet, SDXLUNetWrapper, SDXLUNetControlWrapper,
    SDXLUNetIPAdapterWrapper,
)


# ---------------------------------------------------------------------------
# CLIP compile — daydream has the CLIP model spec but no compile_clip; port ours.
# ---------------------------------------------------------------------------
def compile_clip(text_encoder, model_data, onnx_path, onnx_opt_path, engine_path,
                 opt_batch_size=1, engine_build_options=None, output_hidden_states=False,
                 penultimate=False):
    engine_build_options = engine_build_options or {}
    text_encoder = text_encoder.to(torch.device("cuda"), dtype=torch.float16)

    # librediffusion fix: SDXL uses the PENULTIMATE hidden layer (hidden_states[-2]) for BOTH
    # text encoders' sequence embeds (not last_hidden_state). penultimate=True for SDXL clip1+clip2.
    if output_hidden_states:
        class CLIPWithHiddenStates(torch.nn.Module):
            def __init__(self, clip_model, penultimate):
                super().__init__()
                self.clip_model = clip_model
                self.penultimate = penultimate

            def forward(self, input_ids):
                outputs = self.clip_model(input_ids, output_hidden_states=True, return_dict=True)
                seq = outputs.hidden_states[-2] if self.penultimate else outputs.last_hidden_state
                return seq, outputs.text_embeds

        export_model = CLIPWithHiddenStates(text_encoder, penultimate)
    elif penultimate:
        # clip1 (SDXL): keep 2 outputs to match the CLIP model spec; swap the first (seq embeds
        # the C++ reads) to the penultimate hidden layer.
        class CLIPPenultimate(torch.nn.Module):
            def __init__(self, clip_model):
                super().__init__()
                self.clip_model = clip_model

            def forward(self, input_ids):
                outputs = self.clip_model(input_ids, output_hidden_states=True, return_dict=True)
                return outputs.hidden_states[-2], outputs.pooler_output

        export_model = CLIPPenultimate(text_encoder)
    else:
        export_model = text_encoder

    builder = EngineBuilder(model_data, export_model, device=torch.device("cuda"))
    builder.build(onnx_path, onnx_opt_path, engine_path, opt_batch_size=opt_batch_size,
                  **engine_build_options)


@dataclass
class LoraSpec:
    path: str
    weight: float = 1.0
    weight_name: str = None  # HF-repo subfile (e.g. a kohya .safetensors inside a multi-file repo)
    runtime: bool = False    # ":runtime" -> kept UNFUSED with a per-adapter runtime lora_scale input

    @classmethod
    def parse(cls, spec: str) -> "LoraSpec":
        # librediffusion: "repo|weight_name" picks a specific file inside an HF LoRA repo
        # (e.g. ByteDance/Hyper-SD|Hyper-SD15-4steps-lora.safetensors). load_lora forwards
        # weight_name= to diffusers. Distinct '|' separator avoids the path:floatweight ':' clash.
        # "PATH:runtime" -> runtime-scalable (engine gets a lora_scale slot); "PATH:0.8" -> baked weight.
        # The suffix ends the whole spec, so it is read before splitting off "|weight_name".
        weight, runtime = 1.0, False
        if ":" in spec:
            last = spec.rfind(":")
            suffix = spec[last + 1:]
            if suffix == "runtime":
                spec, runtime = spec[:last], True
            else:
                try:
                    spec, weight = spec[:last], float(suffix)
                except ValueError:
                    pass
        wn = None
        if "|" in spec:
            spec, wn = spec.split("|", 1)
        return cls(path=spec, weight=weight, weight_name=wn, runtime=runtime)


def _resolve_weights_file(spec):
    """"REPO|file" -> the downloaded file; anything else is a local path, returned as is."""
    if "|" in spec:
        from huggingface_hub import hf_hub_download
        repo, fn = spec.split("|", 1)
        return hf_hub_download(repo, fn)
    return spec


def load_unet_weights(unet, spec):
    """Replace `unet`'s weights with the full state dict named by --unet. Strict, so a checkpoint for
    another architecture (an SD1.5 UNet on an SDXL base, a ComfyUI single-file with prefixed keys)
    fails here instead of exporting an engine that produces noise."""
    if os.path.isdir(spec):
        from diffusers import UNet2DConditionModel
        sd = UNet2DConditionModel.from_pretrained(spec).state_dict()
    else:
        path = _resolve_weights_file(spec)
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(path)
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True)
    unet.load_state_dict(sd, strict=True)
    print(f"Replaced UNet weights from {spec} ({len(sd)} tensors)")


def _splice_lora_scale(onnx_path, out_path, ranks, adapter_names):
    """Add a runtime `lora_scale[N]` input to an UNFUSED-LoRA UNet ONNX (N = #runtime adapters).

    Each LoRA branch in the traced graph is  ...-> MatMul(B[r,d]) -> Mul(scaling const) -> Add(base).
    We multiply each scaled delta by lora_scale[adapter_slot] before the Add. At lora_scale=1 the result
    is identical to the baked/fused engine; 0 removes that LoRA; in between scales it inside every layer.
    Branches are detected structurally (lora_B = a MatMul whose weight initializer is 2D with first dim
    in `ranks`, feeding a Mul that feeds an Add) — the traced graph strips lora names, so we must NOT key
    on names except to assign the per-adapter slot. Returns (N, n_branches)."""
    import onnx
    from onnx import helper, TensorProto
    from collections import defaultdict
    m = onnx.load(onnx_path, load_external_data=False)
    g = m.graph
    shapes = {i.name: list(i.dims) for i in g.initializer}
    consumers = defaultdict(list)
    for nd in g.node:
        for i in nd.input:
            consumers[i].append(nd)
    N = max(1, len(adapter_names))
    LS = "lora_scale"
    g.input.append(helper.make_tensor_value_info(LS, TensorProto.FLOAT16, [N]))
    # one Gather per slot up front: lora_scale[i] -> scalar-ish [1] reused by every branch of adapter i
    slot_nodes, slot_out = [], []
    for i in range(N):
        idx = f"{LS}_idx{i}"; out = f"{LS}_s{i}"
        g.initializer.append(helper.make_tensor(idx, TensorProto.INT64, [1], [i]))
        slot_nodes.append(helper.make_node("Gather", [LS, idx], [out], axis=0, name=f"{LS}/gather{i}"))
        slot_out.append(out)

    def slot_of(node):
        if N == 1:
            return 0
        for i, a in enumerate(adapter_names):
            if a in node.name:
                return i
        return 0

    # lora_B = a MatMul whose weight is 2D with a dim == rank (the rank can be either axis), and whose
    # output reaches an Add (the residual base+delta) DIRECTLY (fp8: scaling folded into the weight) or
    # via a single Mul (non-fp8: the PEFT scaling Mul). lora_A also has a rank-dim weight but its output
    # feeds a Cast/MatMul (the up-projection), not an Add -> it never matches. We splice a
    # Mul(lora_B_out, lora_scale[slot]) and rewire whatever consumed lora_B_out (the Add, or the scaling Mul).
    spliced = []  # (anchor_node_to_insert_after, new_mul_node)
    for nd in g.node:
        if nd.op_type != "MatMul":
            continue
        if not any(shapes.get(inp) and len(shapes[inp]) == 2 and any(d in ranks for d in shapes[inp])
                   for inp in nd.input):
            continue
        out = nd.output[0]
        cons = consumers.get(out, [])
        reaches_add = any(c.op_type == "Add" for c in cons) or any(
            c.op_type == "Mul" and any(c2.op_type == "Add" for c2 in consumers.get(c.output[0], []))
            for c in cons)
        if not reaches_add:
            continue  # lora_A (feeds Cast/MatMul) — skip
        new_out = out + "_a"
        for c in cons:
            for k, inp in enumerate(c.input):
                if inp == out:
                    c.input[k] = new_out
        spliced.append((nd, helper.make_node("Mul", [out, slot_out[slot_of(nd)]], [new_out],
                                              name=out + "/lora_scale_mul")))
    # rebuild node list: slot gathers first, then originals with each new Mul right after its lora_B MatMul
    nodes = list(g.node)
    pos = {id(n): i for i, n in enumerate(nodes)}
    for anchor, nn in sorted(spliced, key=lambda p: pos[id(p[0])], reverse=True):
        nodes.insert(pos[id(anchor)] + 1, nn)
    del g.node[:]
    g.node.extend(slot_nodes + nodes)
    onnx.save(m, out_path)
    onnx.checker.check_model(out_path)
    return N, len(spliced)


def build_runtime_lora_unet(wrapped_unet, unet_model, onnx_path, engine_path,
                            opt_h, opt_w, opt_batch, static_batch, static_shape, ranks, adapter_names):
    """Export the UNFUSED UNet (LoRA as ops), splice the runtime lora_scale input, build the engine.
    Bypasses the daydream onnxslim step (which OOMs on >2GB SDXL ONNX) and adds lora_scale to the TRT
    input profile. Writes a `lora_runtime.json` sidecar so the C++/node know the slot order."""
    from cuda.bindings import runtime as cudart  # cuda-python 13: cudart under cuda.bindings.runtime
    from streamdiffusion.acceleration.tensorrt.utilities import export_onnx, Engine
    export_onnx(wrapped_unet, onnx_path, unet_model, opt_h, opt_w, opt_batch, onnx_opset=19)
    alpha = onnx_path[:-5] + "_lora.onnx"
    N, nb = _splice_lora_scale(onnx_path, alpha, ranks, adapter_names)
    print(f"[runtime-lora] lora_scale[{N}] spliced over {nb} branches; slots={adapter_names}")
    prof = unet_model.get_input_profile(opt_batch, opt_h, opt_w,
                                        static_batch=static_batch, static_shape=static_shape)
    prof["lora_scale"] = ((N,), (N,), (N,))
    _, free_mem, _ = cudart.cudaMemGetInfo()
    Engine(engine_path).build(alpha, fp16=True, input_profile=prof,
                              workspace_size=int(free_mem * 0.75),
                              timing_cache=engine_path.replace(".engine", ".timing.cache"),
                              builder_optimization_level=5)
    # (num_runtime_loras is recorded in bundle.json by write_manifest at the end of main() — the per-engine
    #  builder cleanup wipes any non-.engine file we'd write into the bundle dir here.)
    return N


def parse_args():
    p = argparse.ArgumentParser(description="Export TensorRT engines (daydream API) for the C++ engine")
    p.add_argument("-t", "--type", choices=["sd15", "sdxl", "klein", "flux3", "img2img-turbo", "jeveration"], default="sd15",
                   help="sd15/sdxl: this script's native diffusers export. img2img-turbo: GaParmar "
                        "pix2pix-turbo skip-VAE (1-step, sd-turbo base; --model = a pretrained name "
                        "like edge_to_image, or a path to a *.pkl). klein: FLUX.2-klein 4B or 9B "
                        "(dispatches to the vendored klein export scripts in ./src/streamdiffusion/klein/; "
                        "needs the unified venv with diffusers Flux2 + nvidia-modelopt). jeveration: "
                        "Jeveration text-to-image + image-to-image, 512x512 batch 1 (--model = the HF "
                        "weights repo or a local dir with jeveration.pt + decoder512.pt + "
                        "source_decoder512.pt).")
    p.add_argument("--klein-scripts-dir",
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "src", "streamdiffusion", "klein"),
                   help="dir holding export_klein.py / build_klein_engines.py / export_klein_fp8_calib.py")
    p.add_argument("--flux3-ref", default=os.environ.get("FLUX3_REF", ""),
                   help="flux3 only: a github.com/black-forest-labs/flux-3-image-klein checkout to "
                        "export from instead of the vendored copy")
    p.add_argument("--jeveration-ref", default=os.environ.get("JEVERATION_REF", ""),
                   help="jeveration only: a github.com/Carol-lyh/Jeveration checkout to export from "
                        "instead of the vendored copy")
    p.add_argument("--jeveration-calib-images", default="",
                   help="jeveration --fp8 only: a directory of photos to calibrate the image-to-image FP8 "
                        "decide engine on (default: renders of the bf16 model)")
    p.add_argument("--jeveration-t2i-only", action="store_true",
                   help="jeveration only: skip the image-to-image engines (vision / decide_i2i / "
                        "source_decoder, ~10 GB)")
    p.add_argument("--klein-quality", choices=["speed", "quality", "both"], default="both",
                   help="klein/flux3: speed=fp8 transformer, quality=bf16, both")
    p.add_argument("--weight-streaming", action="store_true",
                   help="klein: build the transformer and Qwen engines so a GPU too small to hold them "
                        "streams their weights from host memory on every run, much slower than "
                        "keeping them resident. Without it, loading fails when they do not fit.")
    p.add_argument("--hw-compat", choices=["none", "ampere_plus", "same_cc"], default="none",
                   dest="hw_compat",
                   help="TensorRT hardware compatibility. none=engine locked to the BUILD gpu's arch "
                        "(fastest/smallest, default). ampere_plus=portable across SM 8.0+ GPUs "
                        "(Ampere/Ada/Hopper/Blackwell) at ~5-15%% inference cost + larger engine. "
                        "same_cc=portable within the same compute capability.")
    p.add_argument("-m", "--model", help="Diffusers model repo or local snapshot")
    p.add_argument("-o", "--output", default="./engines")
    p.add_argument("-l", "--lora", action="append", dest="loras", default=[], metavar="PATH[:WEIGHT]")
    p.add_argument("--lora-scale", type=float, default=1.0)
    # Step-distilled models that ship ONLY a UNet on top of a stock base (DMD2, NitroFusion, ...):
    # --model is the base the text encoders / scheduler come from, --unet replaces the UNet weights.
    p.add_argument("--unet", default=None, metavar="REPO|FILE or PATH",
                   help="sd15/sdxl: replace the base UNet's weights with this full UNet state dict "
                        "(e.g. \"tianweiy/DMD2|dmd2_sdxl_1step_unet_fp16.bin\", a local .bin/"
                        ".safetensors, or a diffusers UNet dir). Loaded strictly: it must match --model's "
                        "UNet architecture.")
    p.add_argument("--unet-timestep-scale", type=float, default=1.0, metavar="S",
                   help="sd15/sdxl: models distilled with a shifted timestep: the UNet is fed and "
                        "x0 is predicted at floor(t*S) while noise is injected at t. NitroFusion: 0.25 "
                        "(Realism, shifted_timestep=250) or 0.5 (Vibrant, 500). Recorded in bundle.json "
                        "as unet_timestep_scale and applied by the host; the engine itself is unchanged.")
    p.add_argument("--no-fuse-lora", action="store_true",
                   help="EXPERIMENT: keep the LoRA active as graph ops (unfused) instead of fusing it "
                        "into the weights. The trace then emits lora_A/lora_B matmuls (scale baked at "
                        "1.0) — the basis for a runtime lora_scale engine input.")
    # ControlNet: when set, ALSO export a controlnet.engine (the ControlNet model) AND a
    # controlnet-variant unet.engine that has the input_control_NN / input_control_middle residual
    # inputs (ControlNetUNetExportWrapper). The C++ pipeline runs the controlnet engine, then feeds its
    # residuals into the UNet's extra inputs. SD1.5 only for now.
    p.add_argument("--controlnet", default=None, metavar="HF_REPO",
                   help="HF ControlNet repo (e.g. lllyasviel/control_v11p_sd15_canny) — exports "
                        "controlnet.engine + a control-aware unet.engine")
    # IP-Adapter is BAKED into the UNet engine (to_k_ip/to_v_ip + projection traced in): the unet.engine
    # becomes an IP variant with encoder_hidden_states seq 77+num_tokens + an ipadapter_scale[num_ip_layers]
    # fp32 input. Image tokens are computed HOST-SIDE and fed in at runtime (external).
    p.add_argument("--ipadapter", default=None, metavar="CKPT",
                   help="IP-Adapter checkpoint (.bin/.safetensors path or HF file) — bakes IP attention "
                        "into unet.engine")
    p.add_argument("--ipadapter-encoder", default=None, metavar="DIR",
                   help="CLIP image encoder dir for IP-Adapter (default: h94/IP-Adapter image_encoder)")
    p.add_argument("--v2v", action="store_true",
                   help="StreamV2V: export a kvo_cache extended-self-attention UNet (kvo_cache_in/out_*). "
                        "Each frame banks its K/V; the next frame concatenates the banked K/V into self-"
                        "attention for temporal coherence. SD1.5 only; not combinable with "
                        "--controlnet/--ipadapter/--fp8. The C++ forward_v2v drives this engine.")
    p.add_argument("--v2v-inject", action="store_true",
                   help="StreamV2V FULL: extended self-attention + feature injection. Uses a 3-component "
                        "cache [K,V,O] (also banks attention OUTPUTS) and bakes get_nn_feats into the "
                        "up_blocks.1 / mid_block self-attn layers. Implies --v2v. ToMe bank compaction is "
                        "host-side (C++). SD1.5 only.")
    p.add_argument("--v2v-fi-strength", type=float, default=0.8,
                   help="Feature-injection blend strength baked into the engine (original demo: 0.95).")
    p.add_argument("--v2v-fi-threshold", type=float, default=0.98,
                   help="Feature-injection cosine-NN threshold baked into the engine (original demo: 0.95).")
    p.add_argument("--min-batch", type=int, default=1)
    p.add_argument("--max-batch", type=int, default=2)
    p.add_argument("--opt-batch", type=int, default=2)
    p.add_argument("--min-resolution", type=int, default=512)
    p.add_argument("--max-resolution", type=int, default=1024)
    # librediffusion fork: independent W/H ranges for non-square engines. When unset,
    # they default to the square --min/--max-resolution (so square callers are unchanged).
    p.add_argument("--min-width", type=int, default=None)
    p.add_argument("--max-width", type=int, default=None)
    p.add_argument("--min-height", type=int, default=None)
    p.add_argument("--max-height", type=int, default=None)
    p.add_argument("--opt-height", type=int, default=None)
    p.add_argument("--opt-width", type=int, default=None)
    p.add_argument("--builder-optimization-level", type=int, default=5,
                   help="TRT builder optimization level 0-5 (user-facing toggle)")
    # FP8 (e4m3) UNet: modelopt-calibrate + quantize the heavy attention/FF/conv compute to FP8 (the
    # diffusion FP8 recipe — sensitive embedders/conv_in/out stay fp16). Targets the 41-58% tensor-GEMM
    # slice that profiling found DRAM-bound on SDXL. Needs nvidia-modelopt. Engine I/O is unchanged
    # (the C++ node loads it like any unet.engine). SDXL is the intended target; works for SD too.
    p.add_argument("--fp8", action="store_true",
                   help="FP8-quantize the UNet compute (modelopt e4m3, diffusion recipe). SDXL/SD; "
                        "jeveration: also build decide_fp8.engine (+ decide_i2i_fp8.engine), opt-in at runtime.")
    # RIFE is model-agnostic (it interpolates decoded RGB frames), so any bundle can carry the engine
    # the node's "Interpolation exp" control needs. Always on for klein, opt-in elsewhere.
    p.add_argument("--rife", action="store_true",
                   help="also build rife_ifnet_fp16.plan (frame interpolation) into --output")
    a = p.parse_args()
    if a.model is None:
        a.model = ("black-forest-labs/FLUX.2-klein-4B" if a.type == "klein"
                   else JEVERATION_REPO if a.type == "jeveration"
                   else "SimianLuo/LCM_Dreamshaper_v7")
    # librediffusion fork: square --min/--max-resolution act as shortcuts that set both
    # axes when the per-axis flags aren't given.
    a.min_width = a.min_width if a.min_width is not None else a.min_resolution
    a.max_width = a.max_width if a.max_width is not None else a.max_resolution
    a.min_height = a.min_height if a.min_height is not None else a.min_resolution
    a.max_height = a.max_height if a.max_height is not None else a.max_resolution
    a.opt_height = a.opt_height or a.max_height
    a.opt_width = a.opt_width or a.max_width
    a.lora_specs = [LoraSpec.parse(x) for x in a.loras]
    if not 0.0 < a.unet_timestep_scale <= 1.0:
        p.error("--unet-timestep-scale must be in (0, 1]")
    if a.type not in ("sd15", "sdxl") and (a.unet or a.unet_timestep_scale != 1.0):
        p.error("--unet / --unet-timestep-scale only apply to --type sd15/sdxl")
    if a.type == "flux3" and a.lora_specs:
        p.error("--type flux3 does not take LoRAs yet")
    if a.type == "jeveration" and a.lora_specs:
        p.error("--type jeveration does not take LoRAs")
    if a.type == "klein" and any(s.runtime for s in a.lora_specs):
        p.error("--type klein bakes its LoRAs into the transformer; :runtime is not supported")
    # klein has its own native geometry (320x576) and the sd15/sdxl resolution defaults are meaningless
    # for it -- silently building a 1024x1024 klein would quadruple Lp and the engine with it. So the
    # klein path only takes a resolution the caller actually asked for.
    _res_flags = ("--min-resolution", "--max-resolution", "--min-width", "--max-width",
                  "--min-height", "--max-height", "--opt-width", "--opt-height")
    a.resolution_explicit = any(arg == f or arg.startswith(f + "=")
                                for arg in sys.argv[1:] for f in _res_flags)
    a.klein_quality_explicit = any(arg == "--klein-quality" or arg.startswith("--klein-quality=")
                                   for arg in sys.argv[1:])
    return a


def klein_model_key(model_dir):
    """Fingerprint the Diffusers inputs, including mutable local snapshots and HF blob links."""
    import hashlib
    root = Path(model_dir)
    digest = hashlib.sha256()
    paths = [root / "model_index.json"]
    for component in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
        paths.extend(sorted((root / component).glob("*")))
    for p in paths:
        if p.is_file():
            st = p.stat()
            digest.update(repr((str(p.relative_to(root)), str(p.resolve()), st.st_size,
                                st.st_mtime_ns, st.st_ctime_ns)).encode())
    return digest.hexdigest()


def klein_fuse_loras(base_dir, base_key, specs, dst_prefix):
    """Bake LoRAs into a klein snapshot that the klein scripts read like any other --model directory.

    Only the transformer is rewritten. The other Diffusers components link to the base when the
    OS permits it. Hash the converted adapter tensors, not just their names:
    replacing a local file or updating a Hub revision must invalidate the fusion and calibration."""
    import hashlib, json, shutil
    from diffusers import Flux2KleinPipeline
    adapters = []
    for s in specs:
        kw = {"weight_name": s.weight_name} if s.weight_name else {}
        # The pinned Flux2 loader converts AI-toolkit diffusion_model.{double,single}_blocks,
        # including the shared A and split B of the published adapter's fused QKV projections.
        sd, metadata = Flux2KleinPipeline.lora_state_dict(s.path, return_lora_metadata=True, **kw)
        if not sd or any(not k.startswith("transformer.") for k in sd):
            raise ValueError(f"{s.path}: expected a non-empty transformer-only Klein LoRA")
        digest = hashlib.sha256()
        for k, t in sorted(sd.items()):
            digest.update(repr((k, str(t.dtype), tuple(t.shape))).encode())
            digest.update(t.contiguous().reshape(-1).view(torch.uint8).numpy())
        adapters.append((s, sd, metadata, digest.hexdigest()))
    key = json.dumps({"base": base_key, "loras": [
        {**vars(s), "sha256": digest, "metadata": metadata} for s, _, metadata, digest in adapters
    ]}, sort_keys=True)
    dst = f"{dst_prefix}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
    if os.path.exists(os.path.join(dst, "fused_loras.json")):
        print(f"[klein] reusing LoRA-fused snapshot {dst}")
        return dst

    pipe = Flux2KleinPipeline.from_pretrained(base_dir, text_encoder=None, tokenizer=None, vae=None,
                                              torch_dtype=torch.bfloat16)
    for i, (s, sd, metadata, _) in enumerate(adapters):
        name = f"lora{i}"
        pipe.load_lora_into_transformer(sd, transformer=pipe.transformer, metadata=metadata,
                                        adapter_name=name, _pipeline=pipe)
        # PEFT can warn and ignore unmatched keys. Require every converted A/B target to have
        # received the named adapter before baking it into a snapshot labeled as adapted.
        targets = {k.removeprefix("transformer.").rsplit(".lora_", 1)[0]
                   for k in sd if ".lora_A." in k or ".lora_B." in k}
        for path in targets:
            mod = pipe.transformer.get_submodule(path)
            for side in ("lora_A", "lora_B"):
                key = f"transformer.{path}.{side}.weight"
                loaded = getattr(mod, side)
                if key not in sd or name not in loaded or loaded[name].weight.shape != sd[key].shape:
                    raise ValueError(f"{s.path}: {key} was not loaded into {path}")
        if not targets:
            raise ValueError(f"{s.path}: no transformer LoRA weights")
        pipe.fuse_lora(components=["transformer"], adapter_names=[name], lora_scale=s.weight,
                       safe_fusing=True)
        if any(name not in pipe.transformer.get_submodule(p).merged_adapters for p in targets):
            raise RuntimeError(f"{s.path}: PEFT did not merge every converted projection")
        pipe.unload_lora_weights()
        print(f"[klein] fused {len(targets)} projections from {s.path} @ {s.weight}")

    tmp = dst + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    pipe.transformer.save_pretrained(os.path.join(tmp, "transformer"))
    for entry in ("model_index.json", "scheduler", "text_encoder", "tokenizer", "vae"):
        src, dest = Path(base_dir, entry).resolve(), Path(tmp, entry)
        try:
            dest.symlink_to(src, target_is_directory=src.is_dir())
        except OSError:
            # Windows without symlink privileges: copy only the required Diffusers components.
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dest)
    with open(os.path.join(tmp, "fused_loras.json"), "w") as f:
        f.write(key)
    shutil.rmtree(dst, ignore_errors=True)
    os.rename(tmp, dst)
    del pipe
    print(f"[klein] LoRA-fused snapshot -> {dst}")
    return dst


def export_klein(args):
    """FLUX.2-klein export: dispatch to the klein scripts (reference run for the calibration and the
    VAE constants -> export ONNX -> build TRT -> FP8 calib -> stage a node-ready bundle). Runs in THIS
    interpreter's venv (the unified venv has diffusers Flux2 + nvidia-modelopt), driving the scripts'
    paths via env-var overrides. --output is the final bundle dir (gets the *.plan + tokenizer.json +
    bn_*.bin + rife the score node loads). Everything comes from the model and this repo: no external
    activation dumps, no prebuilt-engine reference dir."""
    import json, subprocess, shutil
    from huggingface_hub import snapshot_download
    sd = args.klein_scripts_dir
    out = os.path.abspath(args.output)
    onnx_dir = out + "_onnx-klein"
    eng_dir = out + "_engine-klein"
    calib_dir = out + "_calib-klein"
    os.makedirs(out, exist_ok=True)
    model_dir = (os.path.abspath(args.model) if os.path.isdir(args.model) else
                 snapshot_download(args.model, allow_patterns=[
                     "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
                     "transformer/*", "vae/*"]))
    root = Path(model_dir)
    index = json.loads((root / "model_index.json").read_text())
    if index["_class_name"] != "Flux2KleinPipeline":
        raise ValueError(f"{model_dir}: expected Flux2KleinPipeline, got {index['_class_name']}")
    distilled = index.get("is_distilled", False)  # matches Flux2KleinPipeline's default
    config = json.loads((root / "transformer/config.json").read_text())
    context_dim = config["joint_attention_dim"]
    qwen = json.loads((root / "text_encoder/config.json").read_text())
    if context_dim != 3 * qwen["hidden_size"] or qwen["num_hidden_layers"] < 27:
        raise ValueError("Klein requires Qwen hidden layers 9, 18, 27 stacked to joint_attention_dim")
    if config["in_channels"] != 128 or config.get("guidance_embeds", False):
        raise ValueError("unsupported Klein transformer (expected 128 latent channels, no guidance embedding)")
    base_key = klein_model_key(model_dir)
    if args.lora_specs:
        model_dir = klein_fuse_loras(model_dir, base_key, args.lora_specs, out + "_model-klein")
    width = args.opt_width if args.resolution_explicit else 320
    height = args.opt_height if args.resolution_explicit else 576
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError(f"Klein resolution must use positive multiples of 16, got {width}x{height}")
    lp = (height // 16) * (width // 16)
    print(f"[klein] {width}x{height} (Lp={lp}) model={model_dir}")

    # FP8 Q/DQ engines need Ada (SM 8.9) or newer. TensorRT only says so when it builds the engine --
    # the LAST step -- so on an Ampere card the default --klein-quality both died after the whole ONNX
    # export and all four bf16 engines were already done ("Error Code 9: Networks with FP8 Q/DQ layers
    # require hardware with FP8 support"). Decide it here instead, before any work.
    quality = args.klein_quality
    if quality in ("speed", "both"):
        cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        if cc is not None and cc < (8, 9):
            why = (f"[klein] {torch.cuda.get_device_name(0)} is SM {cc[0]}.{cc[1]}; TensorRT needs "
                   "SM 8.9 (Ada) or newer to build an FP8 engine")
            if args.klein_quality_explicit:
                raise SystemExit(f"{why}.\nRe-run with --klein-quality quality for the bf16 bundle.")
            print(f"{why} -- falling back to the bf16 transformer alone.")
            quality = "quality"
    # The graph's image sequence is dynamic. Trace it at the legacy Klein size or smaller:
    # retaining a 2K trace alongside the 9B weights exhausts a 24 GB GPU. Calibration and
    # the TensorRT profile still use the requested resolution, including the full reference.
    trace_lp = min(lp, 720)
    env = dict(os.environ, KLEIN_MODEL_DIR=model_dir, KLEIN_ONNX_DIR=onnx_dir, KLEIN_ENGINE_DIR=eng_dir,
               KLEIN_CALIB_DIR=calib_dir, KLEIN_BASE_KEY=base_key, KLEIN_TEXT_LEN="512",
               KLEIN_WIDTH=str(width), KLEIN_HEIGHT=str(height),
               KLEIN_TRACE_LP=str(trace_lp), KLEIN_BAKED_SEQ=str(trace_lp + 512),
               KLEIN_BAKED_COUNT=str(2 * (config["num_layers"] + config["num_single_layers"])),
               KLEIN_HW_COMPAT=args.hw_compat)  # portable-engine flag honored by build_klein_engines/build_one_fp8
    env["KLEIN_WEIGHT_STREAMING"] = "1" if args.weight_streaming else "0"
    # Tracing beside the 9B weights does not fit 24 GB; calibration still runs on the GPU.
    if context_dim > 7680:
        env.setdefault("KLEIN_ONNX_DEVICE", "cpu")
    # A KLEIN_FP8_GOLD left in the caller's environment would silently redirect the FP8 calibration
    # at someone else's activation dump, which is the whole failure mode this path exists to remove.
    # Standalone export_klein_fp8_calib.py still honours it; a build driven from here does not.
    if env.pop("KLEIN_FP8_GOLD", None) is not None:
        print("[klein] ignoring KLEIN_FP8_GOLD from the environment; calibrating from the model")
    py = sys.executable

    def run(script, *a):
        cmd = [py, os.path.join(sd, script), *a]
        print(f"[klein] $ {' '.join(cmd)}")
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            raise SystemExit(f"[klein] {script} failed (exit {r.returncode})")

    # 0. Calibration activations + the VAE/tokenizer side files, from one reference pipeline run.
    #    First because it is the cheapest step that touches the weights: if the model or the venv is
    #    wrong we find out in minutes instead of after the multi-hour ONNX export. It also writes a
    #    reference PNG to compare the finished bundle's output against. Idempotent, so a resumed run
    #    does not redo it.
    calib_meta = os.path.join(calib_dir, "calib.json")
    reuse = False
    if os.path.exists(calib_meta):
        try:
            prev = json.loads(Path(calib_meta).read_text())
        except (OSError, ValueError):
            prev = {}
        # The tensors are geometry-specific, so reusing a calibration built at another resolution
        # would calibrate FP8 on activations the engine will never see.
        same = (prev.get("width"), prev.get("height"), prev.get("Lt")) == (width, height, 512)
        if (same and prev.get("model_dir") == model_dir and prev.get("base_key") == base_key
                and prev.get("capture_version") == 2
                and prev.get("prompt_override") == env.get("KLEIN_CALIB_PROMPT")
                and isinstance(prev.get("files"), dict) and prev["files"]
                and all((p := Path(calib_dir, f)).is_file() and p.stat().st_size == size
                        for f, size in prev["files"].items())):
            print(f"[klein] reusing calibration in {calib_dir}")
            reuse = True
        else:
            print(f"[klein] calibration in {calib_dir} is for "
                  f"{prev.get('width')}x{prev.get('height')} / {prev.get('model_dir')}; "
                  f"regenerating for {width}x{height}")
    if not reuse:
        Path(calib_meta).unlink(missing_ok=True)
        run("make_klein_calib.py")

    # 1. ONNX export (transformer bf16 + vae + qwen)
    run("export_klein.py", "--which", "all")
    # 1b. fix the qwen ONNX: the legacy TorchScript exporter mis-types the attention sqrt->cast->mul chain
    #     as COMPLEX128, which TRT rejects. fix_qwen_complex.py rewrites model.onnx -> model_fixed.onnx
    #     (which build_klein_engines.py's build_qwen consumes). REQUIRED before step 2.
    run("fix_qwen_complex.py")
    # TorchScript can bake Lp+Lt into the per-block RoPE reshapes despite symbolic input axes.
    # Remove that literal before building a profile that also accepts a full reference at 2*Lp.
    run("fix_klein_dynamic_seq.py")
    # 2. bf16 TRT engines (transformer/qwen/vae_decoder/vae_encoder)
    run("build_klein_engines.py", "--which", "all")
    # 3. FP8-calibrated transformer (speed) — modelopt calib -> ONNX, then build_one_fp8.py -> .plan
    if quality in ("speed", "both"):
        run("export_klein_fp8_calib.py")
        level = env.get("KLEIN_FP8_LEVEL", "all")
        src_graph = "transformer_fp8_calib" + ("" if level == "all" else "_" + level)
        run("fix_klein_dynamic_seq.py", src_graph, "transformer_fp8_calib_dynseq")
        fp8_onnx = os.path.join(onnx_dir, "transformer_fp8_calib_dynseq", "model.onnx")
        fp8_plan = os.path.join(eng_dir, "transformer_fp8_calib.plan")
        run("build_one_fp8.py", fp8_onnx, fp8_plan)

    # 4. stage the node-ready bundle: copy the canonical engines + side files into --output.
    # Never substitute tokenizer or BN data from another model or a previous build.
    build_rife(args, eng_dir, width, height)
    engines = ["qwen3_encoder_bf16.plan", "vae_decoder_bf16.plan", "vae_encoder_bf16.plan",
               "rife_ifnet_fp16.plan"]
    if quality in ("quality", "both"):
        engines.append("transformer_bf16.plan")
    if quality in ("speed", "both"):
        engines.append("transformer_fp8_calib.plan")
    for f in engines:
        shutil.copy2(os.path.join(eng_dir, f), out)
    for f in ("bn_mean.bin", "bn_std.bin", "tokenizer.json"):
        shutil.copy2(os.path.join(calib_dir, f), out)
    for f in ("transformer_bf16.plan", "transformer_fp8_calib.plan"):
        if f not in engines:
            Path(out, f).unlink(missing_ok=True)
    # introspection sidecar: the node reads this (no GPU) to show what loaded + its features.
    write_manifest(out, {
        "model_type": "klein",
        "model_family": "flux2",
        "base_model": args.model, "is_distilled": distilled,
        "joint_attention_dim": context_dim,
        "weight_streaming": args.weight_streaming,
        "loras": args.loras,
        "resolution": {"width": width, "height": height},
        "denoising_steps": 2 if distilled else 20,
        "precision": ("fp8+bf16" if quality == "both"
                      else ("fp8" if quality == "speed" else "bf16")),
        "hw_compat": args.hw_compat,
        "features": {"controlnet": False, "ipadapter": False, "v2v": False, "rife": True,
                     "reference_edit": True},
    }, out)
    for f in sorted(os.listdir(out)):
        print(f"[klein]   {f}  {os.path.getsize(os.path.join(out, f))/1e6:.1f} MB")
    print(f"[klein] DONE -> bundle at {out}")


def export_flux3(args):
    """FLUX.3-image-klein: ONNX export + bf16 (and FP8, per --klein-quality) engines + RIFE, staged
    into --output. Shape-dynamic: 128..1024 px with a 512x512 optimum unless a resolution is passed.
    BFL's inference code is vendored (src/streamdiffusion/flux3/bfl); --flux3-ref overrides it."""
    import subprocess, shutil, glob as _glob
    sd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "streamdiffusion", "flux3")
    out = os.path.abspath(args.output)
    onnx_dir, eng_dir = out + "_onnx-flux3", out + "_engine-flux3"
    os.makedirs(out, exist_ok=True)
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    model_dir = args.model if os.path.isdir(args.model) else (
        _glob.glob(os.path.join(hub, "models--black-forest-labs--flux-3-image-klein", "snapshots", "*")) or [""])[0]
    if not model_dir:
        raise SystemExit("[flux3] flux-3-image-klein not found: pass --model with a snapshot dir, or "
                         "hf download black-forest-labs/flux-3-image-klein")
    if args.resolution_explicit:
        px_min, px_max = min(args.min_width, args.min_height), max(args.max_width, args.max_height)
        opt_w, opt_h = args.opt_width, args.opt_height
    else:
        px_min, px_max, opt_w, opt_h = 128, 1024, 512, 512
    env = dict(os.environ, FLUX3_MODEL_DIR=model_dir, FLUX3_ONNX_DIR=onnx_dir, FLUX3_ENGINE_DIR=eng_dir,
               KLEIN_HW_COMPAT=args.hw_compat, FLUX3_MIN_PX=str(px_min), FLUX3_MAX_PX=str(px_max),
               FLUX3_OPT_WIDTH=str(opt_w), FLUX3_OPT_HEIGHT=str(opt_h))
    ref_args = []
    if args.flux3_ref:
        env["FLUX3_REF"] = os.path.abspath(args.flux3_ref)
        ref_args = ["--ref", env["FLUX3_REF"]]
    else:
        env.pop("FLUX3_REF", None)

    def run(script, *a):
        cmd = [sys.executable, os.path.join(sd, script), *a]
        print(f"[flux3] $ {' '.join(cmd)}")
        if subprocess.run(cmd, env=env).returncode != 0:
            raise SystemExit(f"[flux3] {script} failed")

    quality = args.klein_quality
    if quality in ("speed", "both"):
        cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        if cc is not None and cc < (8, 9):
            why = (f"[flux3] {torch.cuda.get_device_name(0)} is SM {cc[0]}.{cc[1]}; TensorRT needs "
                   "SM 8.9 (Ada) or newer to build an FP8 engine")
            if args.klein_quality_explicit:
                raise SystemExit(f"{why}.\nRe-run with --klein-quality quality for the bf16 bundle.")
            print(f"{why} -- building the bf16 transformer alone.")
            quality = "quality"

    run("export_flux3.py", "--which", "all")
    run("build_flux3_engines.py", "--which", "all")
    files = ["transformer.plan", "qwen.plan", "vae_decoder.plan", "vae_encoder.plan",
             "bn_mean.bin", "bn_std.bin", "tokenizer.json"]
    if quality in ("speed", "both"):
        # the node falls back to transformer.plan, so the bf16 engine stays in the bundle either way
        calib_dir = os.path.join(onnx_dir, "calib")
        run("make_flux3_golden.py", *ref_args, "--out", calib_dir, "--calib")
        run("export_flux3_fp8.py", "--calib", calib_dir)
        run("build_flux3_engines.py", "--which", "transformer_fp8")
        files.append("transformer_fp8.plan")
    for f in files:
        shutil.copy2(os.path.join(eng_dir, f), os.path.join(out, f))
    # the FLUX.3 presets interpolate, so the bundle always carries RIFE, as klein's does
    if args.rife or not os.path.exists(os.path.join(out, "rife_ifnet_fp16.plan")):
        build_rife(args, out)
    write_manifest(out, {
        "model_type": "flux3",
        "model_family": "flux3",
        "base_model": model_dir if os.path.isdir(args.model) else "black-forest-labs/flux-3-image-klein",
        "resolution": {"min": px_min, "max": px_max, "opt_width": opt_w, "opt_height": opt_h},
        "denoising_steps": 4,
        "precision": "fp8+bf16" if quality in ("speed", "both") else "bf16",
        "hw_compat": args.hw_compat,
        "features": {"controlnet": False, "ipadapter": False, "v2v": False, "rife": True,
                     "reference_edit": True, "max_references_tokens": (px_max // 16) ** 2},
    })
    print(f"[flux3] DONE -> bundle at {out}")


JEVERATION_REPO = "linlinlinlinsdada/Jeveration"
JEVERATION_REVISION = "48c66dceebe76fbfa588072547d5360f8029ee29"


def export_jeveration(args):
    """Jeveration: static batch-1 512x512 engines, text-to-image (decide / clip_text / decoder) and,
    unless --jeveration-t2i-only, image-to-image (vision / decide_i2i / source_decoder), + the
    random-state tables + the Qwen3.5 tokenizer, staged into --output. The upstream inference package is
    vendored (src/streamdiffusion/jeveration/upstream); --jeveration-ref overrides it."""
    import subprocess, shutil, time
    sd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "streamdiffusion", "jeveration")
    out = os.path.abspath(args.output)
    onnx_dir, eng_dir = out + "_onnx-jeveration", out + "_engine-jeveration"
    i2i = not args.jeveration_t2i_only
    os.makedirs(out, exist_ok=True)
    if os.path.isdir(args.model):
        weights, revision = os.path.abspath(args.model), None
    else:
        from huggingface_hub import snapshot_download
        revision = JEVERATION_REVISION if args.model == JEVERATION_REPO else None
        weights = snapshot_download(args.model, revision=revision,
                                    allow_patterns=["jeveration.pt", "decoder512.pt", "config.json"]
                                    + (["source_decoder512.pt"] if i2i else []))
    for f in ("jeveration.pt", "decoder512.pt") + (("source_decoder512.pt",) if i2i else ()):
        if not os.path.exists(os.path.join(weights, f)):
            raise SystemExit(f"[jeveration] {f} not found in {weights}")
    env = dict(os.environ, JEV_WEIGHTS_DIR=weights, JEV_ONNX_DIR=onnx_dir, JEV_ENGINE_DIR=eng_dir,
               JEV_OPT_LEVEL=str(args.builder_optimization_level), KLEIN_HW_COMPAT=args.hw_compat)
    if args.jeveration_calib_images:
        env["JEV_FP8_CALIB_IMAGES"] = os.path.abspath(args.jeveration_calib_images)
    if args.jeveration_ref:
        env["JEVERATION_REF"] = os.path.abspath(args.jeveration_ref)
    else:
        env.pop("JEVERATION_REF", None)

    def run(script, *a):
        cmd = [sys.executable, os.path.join(sd, script), *a]
        print(f"[jeveration] $ {' '.join(cmd)}")
        if subprocess.run(cmd, env=env).returncode != 0:
            raise SystemExit(f"[jeveration] {script} failed")

    t0 = time.time()
    # one process per graph: the 4B backbone and the codec never share the GPU
    run("export_jeveration.py", "--which", "aux")
    run("export_jeveration.py", "--which", "codec")
    run("export_jeveration.py", "--which", "decide")
    run("build_jeveration_engines.py", "--which", "t2i")
    files = ["decide.engine", "clip_text.engine", "decoder.engine", "random_state.safetensors", "tokenizer.json"]
    if i2i:
        for w in ("vision", "source_decoder", "decide_i2i"):
            run("export_jeveration.py", "--which", w)
        run("build_jeveration_engines.py", "--which", "i2i")
        files += ["vision.engine", "decide_i2i.engine", "source_decoder.engine"]
    if args.fp8:
        # one graph per process; the bf16 ONNX is no longer needed
        shutil.rmtree(onnx_dir, ignore_errors=True)
        run("export_jeveration.py", "--which", "decide_fp8")
        run("build_jeveration_engines.py", "--which", "decide_fp8")
        files.append("decide_fp8.engine")
        if i2i:
            shutil.rmtree(os.path.join(onnx_dir, "decide_fp8"), ignore_errors=True)
            run("export_jeveration.py", "--which", "decide_i2i_fp8")
            run("build_jeveration_engines.py", "--which", "decide_i2i_fp8")
            files.append("decide_i2i_fp8.engine")
    for f in files:
        shutil.move(os.path.join(eng_dir, f), os.path.join(out, f))
    shutil.rmtree(onnx_dir, ignore_errors=True)
    import importlib.util
    ref = env.get("JEVERATION_REF") or os.path.join(sd, "upstream")
    spec = importlib.util.spec_from_file_location("_jev_config", os.path.join(ref, "jeveration", "config.py"))
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    pin = lambda r: f"{r[0]}@{r[1]}"
    write_manifest(out, {
        "model_type": "jeveration",
        "model_family": "jeveration",
        "weights": (f"{args.model}@{revision}" if revision else args.model),
        "base_model": pin(cfg.BACKBONE),
        "decoder": pin(cfg.TATITOK),
        "clip_text": pin(cfg.CLIP_TEXT),
        "resolution": {"width": cfg.IMAGE_SIZE, "height": cfg.IMAGE_SIZE},
        "batch": {"min": 1, "opt": 1, "max": 1},
        "prompt_tokens": cfg.MAX_PROMPT_TOKENS,
        "codes": cfg.NUM_CODES,
        "codebook_size": cfg.CODEBOOK_SIZE,
        "precision": "bf16+fp8" if args.fp8 else "bf16",
        "builder_optimization_level": args.builder_optimization_level,
        "hw_compat": args.hw_compat,
        "features": {"controlnet": False, "ipadapter": False, "v2v": False, "rife": False,
                     "image_to_image": i2i, "fp8": bool(args.fp8)},
        **({"fp8": {"engines": ["decide_fp8.engine"] + (["decide_i2i_fp8.engine"] if i2i else []),
                    "default": False}} if args.fp8 else {}),
        **({"image_to_image": {"tasks": ["anime", "ghibli", "watercolor", "colorize", "hed", "depth"],
                               "prefix_tokens": 4 + 256 + 1 + cfg.MAX_PROMPT_TOKENS + 9}} if i2i else {}),
    })
    for f in sorted(os.listdir(out)):
        print(f"[jeveration]   {f}  {os.path.getsize(os.path.join(out, f))/1e6:.1f} MB")
    print(f"[jeveration] DONE in {time.time() - t0:.0f}s -> bundle at {out}")


def build_rife(args, out_dir, width=1024, height=1024):
    """Build a RIFE engine whose profile includes this bundle's frame size."""
    import subprocess
    rife_onnx = os.path.join(args.klein_scripts_dir, "assets", "rife_ifnet_fp16.onnx")
    if not os.path.exists(rife_onnx):
        raise SystemExit(f"[rife] vendored ONNX missing at {rife_onnx}")
    plan = os.path.join(out_dir, "rife_ifnet_fp16.plan")
    print(f"[rife] building {plan} from {rife_onnx} ...")
    cmd = [sys.executable, os.path.join(args.klein_scripts_dir, "build_rife.py"), rife_onnx, plan]
    r = subprocess.run(cmd, env=dict(os.environ, KLEIN_HW_COMPAT=args.hw_compat,
                                     RIFE_MAX_WIDTH=str(max(1024, width)),
                                     RIFE_MAX_HEIGHT=str(max(1024, height))))
    if r.returncode != 0:
        raise SystemExit(f"[rife] build_rife.py failed (exit {r.returncode})")


def write_manifest(out_dir, meta, list_engines_dir=None):
    """Write <out_dir>/bundle.json — a tiny introspection sidecar the node reads WITHOUT loading any
    engine into VRAM, to show the user what was loaded (model type, resolution, available features:
    controlnet / ipadapter / v2v / rife). Engine I/O can also be re-derived at load time, but this is
    the zero-cost pre-load preview. Schema is intentionally flat + forward-compatible."""
    import json
    eng_dir = list_engines_dir or out_dir
    engines = sorted(f for f in os.listdir(eng_dir)
                     if f.endswith(".engine") or f.endswith(".plan")) if os.path.isdir(eng_dir) else []
    doc = {"schema_version": 1, **meta, "engines": engines}
    path = os.path.join(out_dir, "bundle.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"  wrote {path}")


def export_img2img_turbo(args):
    """GaParmar img2img-turbo (pix2pix-turbo) export -> a COMPLETE bundle:
        <out>/unet.engine          latent[1,4,h,w], ehs[1,77,1024] -> model_pred (t=999 baked)
        <out>/vae_encoder.engine   image -> latent + enc0..enc3 skips      (skip-VAE encoder)
        <out>/vae_decoder.engine   latent_scaled + s0..s3 (skips) -> image (skip-VAE decoder)
        <out>/clip.engine          sd-turbo CLIPTextModel (1024-dim, last_hidden_state)

    The skip-VAE engines come from the vendored img2img_turbo package (raw TRT, static). CLIP reuses
    the shared compile_clip so the C++ node's prompt path (clip_compute_embeddings) is satisfied —
    sd-turbo's text encoder is a plain CLIPTextModel (penultimate=False: pix2pix uses last_hidden_state).
    """
    from streamdiffusion.img2img_turbo.export import load_model, export_onnx, build_engines

    out = os.path.abspath(args.output)
    os.makedirs(out, exist_ok=True)
    res = args.opt_width
    if args.opt_width != args.opt_height:
        raise SystemExit(f"img2img-turbo engines are square; got {args.opt_width}x{args.opt_height}")

    # --model selects the pretrained variant: a known name (edge_to_image / sketch_to_image_stochastic)
    # or a path to a trained *.pkl. The default --model (an HF repo id) is meaningless here -> edge_to_image.
    KNOWN = ("edge_to_image", "sketch_to_image_stochastic")
    if args.model in KNOWN:
        pretrained_name, pretrained_path = args.model, None
    elif os.path.exists(args.model):
        pretrained_name, pretrained_path = None, args.model
    else:
        print(f"[img2img-turbo] --model '{args.model}' not a known name or a path; using edge_to_image")
        pretrained_name, pretrained_path = "edge_to_image", None

    print(f"[img2img-turbo] model={pretrained_name or pretrained_path} res={res} hw_compat={args.hw_compat} -> {out}")
    # ckpt + onnx dirs live OUTSIDE --output: daydream's compile_clip post-build cleanup os.remove()s
    # every non-.engine entry in the engine dir and chokes on a subdirectory.
    model = load_model(pretrained_name, pretrained_path,
                       ckpt_folder=out.rstrip("/") + "_checkpoints-img2img-turbo")

    onnx_dir = out.rstrip("/") + "_onnx-img2img-turbo"
    export_onnx(model, onnx_dir, res)
    build_engines(onnx_dir, out, res, hw_compat=args.hw_compat,
                  builder_optimization_level=args.builder_optimization_level)

    # CLIP engine (the gap that made standalone img2img-turbo bundles incomplete). sd-turbo text encoder
    # = CLIPTextModel, last_hidden_state -> penultimate=False. Build static (batch 1), matching the engines.
    clip_dim = model.text_encoder.config.hidden_size  # 1024 (sd-turbo / SD2.1 text encoder)
    onnx_clip_dir = out.rstrip("/") + "_onnx-img2img-turbo-clip"
    os.makedirs(onnx_clip_dir, exist_ok=True)
    clip_build_opts = {
        "opt_image_height": res, "opt_image_width": res,
        "min_image_resolution": res, "max_image_resolution": res,
        "min_image_height": res, "max_image_height": res,
        "min_image_width": res, "max_image_width": res,
        "build_static_batch": True, "build_dynamic_shape": False,
        "builder_optimization_level": args.builder_optimization_level,
        "hardware_compatibility": args.hw_compat,
    }
    clip_model = CLIP(device=torch.device("cuda"), max_batch_size=1, min_batch_size=1,
                      embedding_dim=clip_dim)
    o = create_onnx_path("clip", onnx_clip_dir, opt=False)
    oo = create_onnx_path("clip", onnx_clip_dir, opt=True)
    compile_clip(model.text_encoder, clip_model, o, oo, f"{out}/clip.engine",
                 opt_batch_size=1, engine_build_options=clip_build_opts,
                 output_hidden_states=False, penultimate=False)

    if args.rife:
        build_rife(args, out)

    write_manifest(out, {
        "model_type": "img2img-turbo",
        "model_family": "sd",
        "base_model": "stabilityai/sd-turbo",
        "variant": pretrained_name or os.path.basename(args.model),
        "embedding_dim": clip_dim,
        "resolution": {"width": res, "height": res},
        "denoising_steps": 1,
        "precision": "fp16",
        "features": {"controlnet": False, "ipadapter": False, "v2v": False, "rife": args.rife,
                     "skip_vae": True},
    })
    print(f"\n[img2img-turbo] DONE. Bundle at {out}:")
    for f in sorted(os.listdir(out)):
        if f.endswith(".engine"):
            sz = os.path.getsize(os.path.join(out, f)) / (1024 * 1024)
            print(f"  {f}  ({sz:.0f} MB)")


def main():
    args = parse_args()
    if args.type == "klein":
        export_klein(args)
        return
    if args.type == "flux3":
        export_flux3(args)
        return
    if args.type == "img2img-turbo":
        export_img2img_turbo(args)
        return
    if args.type == "jeveration":
        export_jeveration(args)
        return
    device = torch.device("cuda")
    dtype = torch.float16
    is_sdxl = args.type == "sdxl"

    Pipe = StableDiffusionXLPipeline if is_sdxl else StableDiffusionPipeline
    pipe = Pipe.from_pretrained(args.model).to(device=device, dtype=dtype)
    if args.unet:
        load_unet_weights(pipe.unet, args.unet)

    stream = StreamDiffusion(pipe, t_index_list=[30, 45], torch_dtype=dtype, cfg_type="none")

    # LoRAs: load each as a named adapter. BAKED ones (PATH or PATH:weight) are fused into the weights;
    # RUNTIME ones (PATH:runtime) stay active/unfused so the trace emits lora_A/lora_B as ops and a
    # `lora_scale[N]` engine input drives them per-adapter at inference (see build_runtime_lora_unet).
    runtime_adapter_names, runtime_ranks = [], set()
    for i, spec in enumerate(args.lora_specs):
        name = f"lora{i}"
        kw = {"weight_name": spec.weight_name} if spec.weight_name else {}
        stream.load_lora(spec.path, adapter_name=name, **kw)
        kind = "runtime" if spec.runtime else f"baked@{spec.weight}"
        print(f"Loaded LoRA[{name}]: {spec.path} (weight_name={spec.weight_name}, {kind})")
        if spec.runtime:
            runtime_adapter_names.append(name)
    has_runtime = bool(runtime_adapter_names)
    # Runtime LoRA composes with the feature variants: the trace emits LoRA ops on whichever UNet wrapper
    # is built below (plain / ControlNet / IP-Adapter / V2V); build_runtime_lora_unet() splices lora_scale
    # onto that engine's profile, and the C++ forward_* paths all bind lora_scale.
    # FP8 is NOT supported with runtime LoRA: the modelopt fp8 trace MERGES the LoRA into the weight
    # (down@up -> Add(base_weight) -> quantize), i.e. weight-space, so a runtime scale would have to
    # multiply the full [d,d] delta weight every frame for every layer — which defeats the cheap
    # activation-space scaling that makes runtime LoRA worthwhile. Bake the LoRA (drop :runtime) for fp8.
    if has_runtime and args.fp8:
        raise SystemExit("--lora PATH:runtime is not supported with --fp8 (fp8 merges LoRA weight-space). "
                         "Use a baked LoRA (PATH or PATH:weight) with --fp8, or drop --fp8 for runtime LoRA.")
    if args.lora_specs and not (args.no_fuse_lora or has_runtime):
        # Legacy path: no runtime LoRAs -> fuse everything at the shared --lora-scale (unchanged behavior).
        stream.fuse_lora(fuse_unet=True, fuse_text_encoder=True, lora_scale=args.lora_scale,
                         safe_fusing=False)
    elif args.lora_specs and (args.no_fuse_lora or has_runtime):
        # Fuse only the BAKED adapters (each at its own weight); keep the runtime adapters active at 1.0.
        baked = [(f"lora{i}", s) for i, s in enumerate(args.lora_specs) if not s.runtime]
        for name, s in baked:
            stream.pipe.fuse_lora(adapter_names=[name], lora_scale=s.weight, safe_fusing=False)
        if baked:
            print(f"[runtime-lora] fused baked adapters {[n for n, _ in baked]}")
        if runtime_adapter_names:
            stream.pipe.set_adapters(runtime_adapter_names, [1.0] * len(runtime_adapter_names))
            for n in runtime_adapter_names:
                r = getattr(stream.unet.peft_config.get(n, None), "r", None)
                if isinstance(r, dict):
                    runtime_ranks.update(r.values())
                elif r:
                    runtime_ranks.add(r)
            print(f"[runtime-lora] kept UNFUSED: {runtime_adapter_names}  ranks={sorted(runtime_ranks)}")
        else:
            print("[no-fuse-lora] LoRA kept UNFUSED (graph ops, scale=1.0)")

    # TinyVAE (matches the original + what the C++ engine expects).
    taesd = "madebyollin/taesdxl" if is_sdxl else "madebyollin/taesd"
    stream.vae = AutoencoderTiny.from_pretrained(taesd).to(device=device, dtype=dtype)

    os.makedirs(args.output, exist_ok=True)
    # ONNX dir must be OUTSIDE the engine output dir: daydream's builder.build() post-build cleanup
    # os.remove()s every non-.engine entry in the engine dir (and chokes on a subdirectory).
    onnx_dir = args.output.rstrip("/") + "_onnx"
    os.makedirs(onnx_dir, exist_ok=True)

    embedding_dim = 2048 if is_sdxl else stream.text_encoder.config.hidden_size
    # librediffusion fork: a STATIC engine is one where batch and BOTH spatial axes are pinned
    # (min==max==opt per axis). Non-square static engines (e.g. 512x768) are now first-class.
    static = (args.min_batch == args.max_batch
              and args.min_width == args.max_width == args.opt_width
              and args.min_height == args.max_height == args.opt_height)
    build_opts = {
        "opt_image_height": args.opt_height,
        "opt_image_width": args.opt_width,
        # Keep the square keys for backward compat; the per-axis keys below take precedence.
        "min_image_resolution": args.min_resolution,
        "max_image_resolution": args.max_resolution,
        "min_image_height": args.min_height,
        "max_image_height": args.max_height,
        "min_image_width": args.min_width,
        "max_image_width": args.max_width,
        "build_static_batch": static,
        "build_dynamic_shape": not static,
        "builder_optimization_level": args.builder_optimization_level,
        "hardware_compatibility": args.hw_compat,
    }
    print(f"Export: type={args.type} embedding_dim={embedding_dim} static={static} "
          f"hw_compat={args.hw_compat} "
          f"W=[{args.min_width},{args.max_width}] H=[{args.min_height},{args.max_height}] "
          f"opt={args.opt_width}x{args.opt_height} -> {args.output}")

    def onnx_pair(name):
        return create_onnx_path(name, onnx_dir, opt=False), create_onnx_path(name, onnx_dir, opt=True)

    # ---- IP-Adapter: bake the IP attention (to_k_ip/to_v_ip + projection) into stream.unet BEFORE the
    # UNet trace. This installs IPAttnProcessors with loaded weights; the export wrapper then traces them.
    ip_num_tokens = 4
    ip_num_layers = 0
    if args.ipadapter:
        from diffusers_ipadapter.ip_adapter.ip_adapter import IPAdapter
        enc = args.ipadapter_encoder
        if not enc:
            import glob as _glob
            cands = _glob.glob(os.path.join(
                os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                "hub/models--h94--IP-Adapter/snapshots/*/models/image_encoder"))
            if not cands:
                raise RuntimeError("--ipadapter-encoder not given and h94/IP-Adapter image_encoder not "
                                   "in HF cache")
            enc = cands[0]
        print(f"IP-Adapter: loading {args.ipadapter} (encoder {enc})")
        ip = IPAdapter(stream.pipe, args.ipadapter, enc, device=device, dtype=dtype)
        ip_num_tokens = ip.num_tokens
        # num_ip_layers = count of IP cross-attn processors baked onto the UNet.
        from diffusers_ipadapter.ip_adapter.attention_processor import IPAttnProcessor2_0, IPAttnProcessor
        ip_num_layers = sum(
            1 for p in stream.unet.attn_processors.values()
            if isinstance(p, (IPAttnProcessor2_0, IPAttnProcessor)))
        print(f"IP-Adapter: num_tokens={ip_num_tokens} num_ip_layers={ip_num_layers}")

    # ---- StreamV2V kvo: install the extended-self-attention TRT processor on the UNet's self-attn
    # (attn1) modules BEFORE the trace, so the export emits kvo_cache_in_*/kvo_cache_out_* and the
    # attention concatenates the banked K/V. This is the TRT variant (extended-attn only; feature-
    # injection + ToMe are not bakeable into a static graph). SD1.5 only; the C++ forward_v2v drives it.
    kvo_cache_structure = []
    args.v2v = args.v2v or args.v2v_inject   # --v2v-inject implies --v2v
    if args.v2v:
        if is_sdxl or args.controlnet or args.ipadapter or args.fp8:
            raise SystemExit("--v2v is SD1.5-only and not combinable with "
                             "--controlnet/--ipadapter/--fp8 (extended-attn kvo path).")
        from streamdiffusion.acceleration.tensorrt.models.attention_processors import (
            CachedSTAttnProcessor2_0, CachedSTAttnInjectProcessor2_0)
        from streamdiffusion.acceleration.tensorrt.models.utils import get_kvo_cache_info
        from diffusers.models.attention_processor import AttnProcessor2_0
        procs = stream.unet.attn_processors
        n_inst = n_inject = 0
        for name in procs:
            if isinstance(procs[name], AttnProcessor2_0):
                if args.v2v_inject:
                    # feature injection fires on up_blocks.1 / mid_block self-attn (attn1) — the layer
                    # groups the original streamv2v processor gates on. All layers still emit the
                    # 3-component [K,V,O] cache (uniform I/O); only these consume cached_output.
                    inj = name.endswith("attn1.processor") and (
                        "up_blocks.1" in name or "mid_block" in name)
                    procs[name] = CachedSTAttnInjectProcessor2_0(
                        use_feature_injection=inj,
                        feature_injection_strength=args.v2v_fi_strength,
                        feature_similarity_threshold=args.v2v_fi_threshold)
                    n_inject += int(inj)
                else:
                    procs[name] = CachedSTAttnProcessor2_0()
                n_inst += 1
        stream.unet.set_attn_processor(procs)
        _, kvo_cache_structure, kvo_count = get_kvo_cache_info(stream.unet, args.opt_height, args.opt_width)
        print(f"StreamV2V: installed {'INJECT ' if args.v2v_inject else ''}processor on {n_inst} attn "
              f"modules ({n_inject} injection layers); {kvo_count} kvo_cache layers")

    # ---- UNet ----
    if args.v2v:
        # kvo UNet: UNet(use_cached_attn=True) declares kvo_cache_in_*/out_* + the cache input profile;
        # UnifiedExportWrapper traces them via the installed processors. cache_components=3 ([K,V,O]) for
        # the full injection variant (banks attention outputs too), 2 ([K,V]) for extended-attn only.
        unet_model = UNet(stream.unet, fp16=True, device=device, max_batch_size=args.max_batch,
                          min_batch_size=args.min_batch, embedding_dim=embedding_dim,
                          unet_dim=stream.unet.config.in_channels,
                          use_cached_attn=True, image_height=args.opt_height, image_width=args.opt_width,
                          cache_components=3 if args.v2v_inject else 2)
        print(f"StreamV2V UNet ({'inject' if args.v2v_inject else 'extended-attn'}): "
              f"inputs -> {unet_model.get_input_names()}")
        wrapped_unet = UnifiedExportWrapper(stream.unet, use_controlnet=False, use_ipadapter=False,
                                            control_input_names=None, num_tokens=4,
                                            kvo_cache_structure=kvo_cache_structure,
                                            use_v2v_inject=args.v2v_inject)
    elif is_sdxl and args.controlnet:
        # SDXL + ControlNet: SDXLUNet(use_control=True) declares the 9 down + mid input_control_* inputs
        # ALONGSIDE the SDXL text_embeds/time_ids; SDXLUNetControlWrapper feeds them as
        # added_cond_kwargs + down/mid residuals. The C++ pipeline runs the SDXL controlnet engine and
        # injects its 9 down + 1 mid residuals into these inputs.
        unet_model = SDXLUNet(stream.unet, fp16=True, device=device, max_batch_size=args.max_batch,
                              min_batch_size=args.min_batch, embedding_dim=embedding_dim,
                              unet_dim=stream.unet.config.in_channels, use_control=True)
        print(f"SDXL ControlNet UNet: control inputs -> "
              f"{[n for n in unet_model.get_input_names() if n.startswith('input_control')]}")
        wrapped_unet = SDXLUNetControlWrapper(stream.unet)
    elif is_sdxl and args.ipadapter:
        # SDXL + IP-Adapter: UNION of the SDXL spec (text_embeds/time_ids) and the IP-Adapter spec
        # (encoder_hidden_states seq extended to 77+num_tokens + an ipadapter_scale[num_ip_layers] fp32
        # input). The IP attention processors were already BAKED onto stream.unet by the IPAdapter load
        # above; SDXLUNetIPAdapterWrapper converts them to runtime-scale TRT variants (preserving the
        # loaded to_k_ip/to_v_ip weights) and routes ipadapter_scale + added_cond_kwargs.
        unet_model = SDXLUNet(stream.unet, fp16=True, device=device, max_batch_size=args.max_batch,
                              min_batch_size=args.min_batch, embedding_dim=embedding_dim,
                              unet_dim=stream.unet.config.in_channels,
                              use_ipadapter=True, num_image_tokens=ip_num_tokens,
                              num_ip_layers=ip_num_layers)
        print(f"SDXL IP-Adapter UNet: inputs -> {unet_model.get_input_names()} "
              f"(text_maxlen={unet_model.text_maxlen}, num_ip_layers={ip_num_layers})")
        wrapped_unet = SDXLUNetIPAdapterWrapper(stream.unet, num_tokens=ip_num_tokens)
    elif is_sdxl:
        # SDXL needs the extra text_embeds/time_ids inputs. daydream's base UNet spec lacks them →
        # use the ported SDXLUNet spec + SDXLUNetWrapper (takes them as positional args).
        unet_model = SDXLUNet(stream.unet, fp16=True, device=device, max_batch_size=args.max_batch,
                              min_batch_size=args.min_batch, embedding_dim=embedding_dim,
                              unet_dim=stream.unet.config.in_channels)
        wrapped_unet = SDXLUNetWrapper(stream.unet)
    elif args.controlnet:
        # ControlNet-variant UNet: declare the input_control_NN / input_control_middle residual inputs
        # (UNet.use_control + unet_arch) and wrap so the trace takes them as positional graph inputs
        # (ControlNetUNetExportWrapper). The C++ pipeline runs the controlnet engine, then injects its
        # 12 down + 1 mid residuals into these inputs. block_out_channels drives the residual shapes
        # (SD1.5 = 4 blocks (320,640,1280,1280) -> 12 down + mid; see UNet.get_control).
        arch = {"block_out_channels": tuple(stream.unet.config.block_out_channels),
                "layers_per_block": int(stream.unet.config.layers_per_block)}
        unet_model = UNet(stream.unet, fp16=True, device=device, max_batch_size=args.max_batch,
                          min_batch_size=args.min_batch, embedding_dim=embedding_dim,
                          unet_dim=stream.unet.config.in_channels,
                          use_control=True, unet_arch=arch,
                          image_height=args.opt_height, image_width=args.opt_width)
        # control_input_names in the EXACT order the model spec declares them (sorted: 00..11, middle).
        control_input_names = [n for n in unet_model.get_input_names() if n.startswith("input_control")]
        print(f"ControlNet UNet: {len(control_input_names)} control inputs -> {control_input_names}")
        wrapped_unet = ControlNetUNetExportWrapper(stream.unet, control_input_names=control_input_names,
                                                   kvo_cache_structure=[])
    elif args.ipadapter:
        # IP-Adapter-variant UNet: encoder_hidden_states seq extended to 77+num_tokens + an
        # ipadapter_scale[num_ip_layers] fp32 input. Processors were already baked onto stream.unet by
        # the IPAdapter load above -> install_processors=False so the wrapper PRESERVES those weights.
        unet_model = UNet(stream.unet, fp16=True, device=device, max_batch_size=args.max_batch,
                          min_batch_size=args.min_batch, embedding_dim=embedding_dim,
                          unet_dim=stream.unet.config.in_channels,
                          use_ipadapter=True, num_image_tokens=ip_num_tokens, num_ip_layers=ip_num_layers)
        print(f"IP-Adapter UNet: inputs -> {unet_model.get_input_names()} "
              f"(text_maxlen={unet_model.text_maxlen})")
        wrapped_unet = UnifiedExportWrapper(stream.unet, use_controlnet=False, use_ipadapter=True,
                                            control_input_names=None, num_tokens=ip_num_tokens,
                                            kvo_cache_structure=[], install_processors=False)
    else:
        # The forked-diffusers UNet returns (sample, kvo_cache_out); UnifiedExportWrapper normalizes
        # to a single `sample` output (no cached-attn/controlnet/ipadapter here → basic path).
        unet_model = UNet(stream.unet, fp16=True, device=device, max_batch_size=args.max_batch,
                          min_batch_size=args.min_batch, embedding_dim=embedding_dim,
                          unet_dim=stream.unet.config.in_channels)
        wrapped_unet = UnifiedExportWrapper(stream.unet, use_controlnet=False, use_ipadapter=False,
                                            control_input_names=None, num_tokens=4, kvo_cache_structure=[])
    # ---- FP8 (e4m3) UNet quantization (modelopt) — weave FP8 into the trace BEFORE export ----
    # Inserts Q/DQ on the heavy attention/FF/conv compute; sensitive embedders/conv_in-out stay fp16.
    # The TRT-11 build is strongly-typed, so the Q/DQ in the ONNX is honored per-tensor automatically
    # (no builder flag). LRD_FP8_EXPORT tells export_onnx/optimize_onnx to preserve Q/DQ (no
    # constant-folding, no onnxslim). FP8 + ControlNet/IP-Adapter not validated yet -> guard it.
    if args.fp8:
        if args.controlnet or args.ipadapter:
            raise SystemExit("--fp8 with --controlnet/--ipadapter is not supported yet "
                             "(quantize the plain UNet first).")
        from streamdiffusion.acceleration.tensorrt.fp8_quantize import (
            quantize_unet_fp8, build_sdxl_calib_inputs, SDXL_SENSITIVE)
        print("FP8: building calibration inputs + quantizing UNet (e4m3, diffusion recipe)...")
        if is_sdxl:
            calib = build_sdxl_calib_inputs(stream.pipe, args.opt_height, args.opt_width, device, dtype)
        else:
            # SD1.5/SD-turbo: UnifiedExportWrapper.forward(sample, timestep, encoder_hidden_states)
            lh, lw = args.opt_height // 8, args.opt_width // 8
            cdim = stream.text_encoder.config.hidden_size
            calib = []
            for t in (999.0, 800.0, 600.0, 400.0, 200.0, 20.0):
                s = torch.randn((1, 4, lh, lw), device=device, dtype=dtype)
                ehs = torch.randn((1, 77, cdim), device=device, dtype=dtype)
                calib.append((s, torch.tensor([t], device=device, dtype=torch.float32), ehs))
        quantize_unet_fp8(wrapped_unet, calib, high_precision="Half", sensitive=SDXL_SENSITIVE)
        os.environ["LRD_FP8_EXPORT"] = "1"   # gate export_onnx/optimize_onnx to preserve Q/DQ

    o, oo = onnx_pair("unet")
    if has_runtime:
        # Runtime-LoRA: export UNFUSED, splice the lora_scale[N] input, build (skips onnxslim — which OOMs
        # on >2GB SDXL ONNX — and adds the lora_scale profile). Plain SD1.5/SDXL only (gated above).
        wrapped_unet = wrapped_unet.to(device, dtype=dtype)
        build_runtime_lora_unet(
            wrapped_unet, unet_model, o, f"{args.output}/unet.engine",
            args.opt_height, args.opt_width, args.opt_batch,
            static_batch=static, static_shape=static,
            ranks=runtime_ranks or {16, 32, 64}, adapter_names=runtime_adapter_names)
    else:
        compile_unet(wrapped_unet, unet_model, o, oo, f"{args.output}/unet.engine",
                     opt_batch_size=args.opt_batch, engine_build_options=build_opts)
    os.environ.pop("LRD_FP8_EXPORT", None)   # scope the flag to the UNet build only

    # ---- VAE decoder ----
    # The decoder engine traces latent(4ch)->image, but vae.forward is encode->decode. EngineManager
    # temporarily sets vae.forward = vae.decode for the trace; replicate that here.
    vae_dec_model = VAE(device=device, max_batch_size=args.max_batch, min_batch_size=args.min_batch)
    o, oo = onnx_pair("vae_decoder")
    stream.vae.forward = stream.vae.decode
    try:
        compile_vae_decoder(stream.vae, vae_dec_model, o, oo, f"{args.output}/vae_decoder.engine",
                            opt_batch_size=args.opt_batch, engine_build_options=build_opts)
    finally:
        if hasattr(stream.vae, "forward"):
            try:
                delattr(stream.vae, "forward")
            except AttributeError:
                pass

    # ---- VAE encoder ----
    vae_enc = TorchVAEEncoder(stream.vae)
    vae_enc_model = VAEEncoder(device=device, max_batch_size=args.max_batch, min_batch_size=args.min_batch)
    o, oo = onnx_pair("vae_encoder")
    compile_vae_encoder(vae_enc, vae_enc_model, o, oo, f"{args.output}/vae_encoder.engine",
                        opt_batch_size=args.opt_batch, engine_build_options=build_opts)

    # ---- CLIP (and CLIP2 for SDXL) — daydream doesn't build these; the C++ engine needs them ----
    clip_dim = stream.text_encoder.config.hidden_size
    clip_model = CLIP(device=device, max_batch_size=args.max_batch, min_batch_size=args.min_batch,
                      embedding_dim=clip_dim)
    o, oo = onnx_pair("clip")
    compile_clip(stream.text_encoder, clip_model, o, oo, f"{args.output}/clip.engine",
                 opt_batch_size=args.opt_batch, engine_build_options=build_opts,
                 output_hidden_states=False,
                 penultimate=is_sdxl)  # SDXL clip1 uses hidden_states[-2] too

    if is_sdxl:
        # daydream's StreamDiffusion only mirrors pipe.text_encoder as stream.text_encoder; the SDXL
        # second encoder (CLIPTextModelWithProjection) lives on the underlying pipe.
        text_encoder_2 = stream.pipe.text_encoder_2
        clip2_dim = text_encoder_2.config.hidden_size  # 1280
        # CLIPSDXLPooled keeps BOTH outputs (hidden_states seq + text_embeddings pooled) — the C++
        # CLIPWrapper::computeEmbeddingsWithPooled requires them; base CLIP strips the pooled one.
        clip2_model = CLIPSDXLPooled(device=device, max_batch_size=args.max_batch,
                                     min_batch_size=args.min_batch, embedding_dim=clip2_dim)
        o, oo = onnx_pair("clip2")
        compile_clip(text_encoder_2, clip2_model, o, oo, f"{args.output}/clip2.engine",
                     opt_batch_size=args.opt_batch, engine_build_options=build_opts,
                     output_hidden_states=True,  # SDXL CLIP2 needs hidden states + pooled
                     penultimate=True)           # ...from the penultimate layer

    # ---- ControlNet engine (separate from the control-aware UNet above) ----
    if args.controlnet:
        from diffusers import ControlNetModel
        print(f"\nControlNet: loading {args.controlnet}")
        controlnet = ControlNetModel.from_pretrained(args.controlnet, torch_dtype=torch.float16).to(device)
        # create_controlnet_model picks ControlNetTRT (sd15: 12 down + mid, inputs sample/timestep/
        # encoder_hidden_states/controlnet_cond — NO conditioning_scale; the C++ applies scale at
        # injection). embedding_dim from the text encoder (768 for SD1.5).
        cn_model = create_controlnet_model("sdxl" if is_sdxl else "sd15", unet=stream.unet,
                                           min_batch_size=args.min_batch, max_batch_size=args.max_batch,
                                           embedding_dim=embedding_dim,
                                           unet_dim=stream.unet.config.in_channels)
        o, oo = onnx_pair("controlnet")
        compile_controlnet(controlnet, cn_model, o, oo, f"{args.output}/controlnet.engine",
                           opt_batch_size=args.opt_batch, engine_build_options=build_opts)

    # IP-Adapter image side. Baking the cross-attn into unet.engine is only half a usable bundle:
    # without these two engines the node cannot turn the Control/Style texture into IP tokens and
    # silently falls back to externally-fed ones, so the style image appears to do nothing. Built
    # here (rather than in a separate tools/ invocation) so --ipadapter yields a COMPLETE bundle.
    if args.ipadapter:
        print("\n=== IP-Adapter image path (clip_image_encoder + ip_image_proj) ===")
        from export_ipadapter_image_encoder import (
            export_clip_image_encoder, export_ip_image_proj,
            build_engine as build_ip_engine, CLIP_EMBED_DIM)
        enc_onnx = export_clip_image_encoder(Path(onnx_dir), enc)
        proj_onnx, ip_proj_tokens = export_ip_image_proj(Path(onnx_dir), args.ipadapter, embedding_dim)
        mb = max(1, args.max_batch)
        build_ip_engine(enc_onnx, Path(args.output) / "clip_image_encoder.engine",
                        {"pixel_values": [(1, 3, 224, 224), (1, 3, 224, 224), (mb, 3, 224, 224)]})
        build_ip_engine(proj_onnx, Path(args.output) / "ip_image_proj.engine",
                        {"image_embeds": [(1, CLIP_EMBED_DIM), (1, CLIP_EMBED_DIM), (mb, CLIP_EMBED_DIM)]})
        if ip_proj_tokens != ip_num_tokens:
            print(f"[W] ip_image_proj emits {ip_proj_tokens} tokens but the UNet was baked for "
                  f"{ip_num_tokens}; the bundle is inconsistent")

    if args.rife:
        build_rife(args, args.output)

    # introspection sidecar (zero-GPU preview of what the bundle contains)
    write_manifest(args.output, {
        "model_type": args.type,                       # sd15 | sdxl
        "model_family": "sdxl" if is_sdxl else "sd",
        "base_model": args.model,
        "unet": args.unet,
        # Host side: UNet input and x0 coefficients at floor(t * scale), noise injection at t (NitroFusion).
        "unet_timestep_scale": args.unet_timestep_scale,
        "embedding_dim": embedding_dim,
        "resolution": {"min": args.min_resolution, "max": args.max_resolution,
                       "opt_width": args.opt_width, "opt_height": args.opt_height},
        "batch": {"min": args.min_batch, "opt": args.opt_batch, "max": args.max_batch},
        "precision": "fp8" if args.fp8 else "fp16",
        "loras": args.loras,
        "features": {
            "controlnet": bool(args.controlnet),
            "ipadapter": bool(args.ipadapter),
            "v2v": bool(args.v2v),                     # kvo extended-self-attention UNet (--v2v)
            "rife": args.rife,
            "runtime_lora": bool(runtime_adapter_names),
        },
        "controlnet_repo": args.controlnet,
        "ipadapter_ckpt": args.ipadapter,
        "ipadapter_encoder": enc if args.ipadapter else None,
        "ipadapter_num_tokens": ip_num_tokens if args.ipadapter else 0,
        "ipadapter_num_layers": ip_num_layers if args.ipadapter else 0,
        # runtime LoRA: the UNet engine declares a lora_scale[N] input; slot i = the i-th PATH:runtime
        # LoRA in CLI order. The node exposes one scale knob per slot. 0 = none.
        "num_runtime_loras": len(runtime_adapter_names),
        "lora_runtime_slots": [s.path for s in args.lora_specs if s.runtime],
    })

    print(f"\nDONE. Engines in {args.output}:")
    for f in sorted(os.listdir(args.output)):
        if f.endswith(".engine"):
            sz = os.path.getsize(os.path.join(args.output, f)) / (1024 * 1024)
            print(f"  {f}  ({sz:.0f} MB)")


if __name__ == "__main__":
    main()
