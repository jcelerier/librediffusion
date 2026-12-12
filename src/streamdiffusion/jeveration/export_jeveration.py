"""Jeveration ONNX export + host-side bundle files (static batch 1, 512x512).

  decide    : input_ids[1,145] int32, attention_mask[1,145] int32, state[1,128,64] fp32, t[1] fp32
              -> logits[1,128,8192] fp32   (Qwen3.5-4B + folded LoRA + image head + code heads)
  clip_text : ids[1,77] int32 -> text_guidance[1,77,768] fp32
  decoder   : codes[1,128] int32, text_guidance[1,77,768] fp32 -> image[1,3,512,512] fp32
  image-to-image (optional, lazily loaded by the runtime):
  vision         : source[1,3,512,512] fp32 in [0,1] -> vis[1,256,2560] bf16   (Qwen3.5 vision tower + patchify)
  decide_i2i     : input_ids[1,398] int32, attention_mask[1,398] int32, image_pos[1,398] int32, vis[1,256,2560] bf16,
                   position_ids[3,526] int32, state[1,128,64] fp32, t[1] fp32 -> logits[1,128,8192] fp32
  source_decoder : codes[1,128] int32, text_guidance[1,77,768] fp32, source[1,3,512,512] fp32, task[1] int32
                   -> image[1,3,512,512] fp32
  decide_fp8 / decide_i2i_fp8 : the same graphs with FP8 backbone Linears (jev_fp8.py), same I/O
  aux       : random_state.safetensors (mask_emb [64], codebook_std [8192,64] fp32) + the Qwen3.5 tokenizer.json

Env: JEV_WEIGHTS_DIR, JEV_ONNX_DIR (<name>/model.onnx), JEV_ENGINE_DIR (aux files), JEVERATION_REF,
JEV_FP8_CALIB_IMAGES (a directory of image-to-image calibration images; default: renders of the reference).
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

import jev_common as jc

ONNX = Path(os.environ.get("JEV_ONNX_DIR", "./onnx-jeveration"))
ENG = Path(os.environ.get("JEV_ENGINE_DIR", "./engine-jeveration"))


def export(name, net, args, inames, onames):
    raw, out = ONNX / f"{name}_raw", ONNX / name
    shutil.rmtree(raw, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    raw.mkdir(parents=True)
    torch.onnx.export(net, args, str(raw / "model.onnx"), input_names=inames, output_names=onames,
                      opset_version=20, do_constant_folding=False, dynamo=False)
    if len(os.listdir(raw)) == 1:
        raw.rename(out)
    else:
        # >2GB: merge the per-tensor external files into one
        import onnx
        m = onnx.load(str(raw / "model.onnx"), load_external_data=True)
        out.mkdir(parents=True)
        onnx.save(m, str(out / "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                  location="model.onnx.data", size_threshold=1024)
        del m
        shutil.rmtree(raw)
    print("exported", out)


@torch.no_grad()
def export_decide():
    jev = jc.load_jeveration()
    torch.cuda.empty_cache()
    jc.patch_lm_layers()
    jc.patch_sdpa()
    print("folded", jc.fold_lora(jev.lm))
    net = jc.DecideNet(jev).eval()
    ids, mask = jc.example_prompt()
    g = torch.Generator().manual_seed(0)
    args = (ids.cuda(), mask.cuda(), torch.randn(1, jc.N_TOK, 64, generator=g).cuda(), torch.tensor([0.6]).cuda())
    logits = net(*args)
    assert torch.isfinite(logits).all(), "decide: non-finite logits"
    export("decide", net, args, ["input_ids", "attention_mask", "state", "t"], ["logits"])


@torch.no_grad()
def export_decide_i2i():
    jev = jc.load_jeveration()
    torch.cuda.empty_cache()
    jc.patch_lm_layers()
    jc.patch_sdpa()
    print("folded", jc.fold_lora(jev.lm))
    net = jc.DecideI2INet(jev).eval()
    ids, mask, img_pos, pos = jc.example_i2i()
    g = torch.Generator().manual_seed(0)
    vis = (torch.randn(1, jc.N_VIS, jev.hidden, generator=g) * 0.5).bfloat16()
    args = (ids.cuda(), mask.cuda(), img_pos.cuda(), vis.cuda(), pos.cuda(), torch.randn(1, jc.N_TOK, 64, generator=g).cuda(),
            torch.tensor([0.6]).cuda())
    logits = net(*args)
    assert torch.isfinite(logits).all(), "decide_i2i: non-finite logits"
    export("decide_i2i", net, args, ["input_ids", "attention_mask", "image_pos", "vis", "position_ids", "state", "t"],
           ["logits"])


@torch.no_grad()
def export_decide_fp8(i2i):
    import jev_fp8
    jev = jc.load_jeveration(keep_visual=i2i)
    torch.cuda.empty_cache()
    tables = jev_fp8.random_state_tables(jev)
    if i2i:
        d = os.environ.get("JEV_FP8_CALIB_IMAGES")
        if d:
            files = sorted(str(p) for p in Path(d).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
            images = jev_fp8.source_images(files)
        else:
            jc.patch_lm_layers()
            images = jev_fp8.render_sources(jev, tables)
        calib = jev_fp8.i2i_calib(jev.visual, tables, images)
        jev.visual = None
        torch.cuda.empty_cache()
    jc.patch_lm_layers()
    jc.patch_sdpa()
    print("folded", jc.fold_lora(jev.lm))
    if i2i:
        net = jc.DecideI2INet(jev).eval()
    else:
        net = jc.DecideNet(jev).eval()
        calib = jev_fp8.t2i_calib(tables)
    jev_fp8.quantize(net, calib, "decide_i2i" if i2i else "decide")
    args = calib[0]
    logits = net(*args)
    assert torch.isfinite(logits).all(), "decide fp8: non-finite logits"
    if i2i:
        export("decide_i2i_fp8", net, args, ["input_ids", "attention_mask", "image_pos", "vis", "position_ids", "state",
                                             "t"], ["logits"])
    else:
        export("decide_fp8", net, args, ["input_ids", "attention_mask", "state", "t"], ["logits"])


@torch.no_grad()
def export_vision():
    from jeveration.backbone import load_backbone
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lm, visual = load_backbone(None, torch.bfloat16)
    del lm
    jc.patch_sdpa()
    net = jc.VisionNet(visual.cuda().eval()).eval()
    src = torch.rand(1, 3, 512, 512, generator=torch.Generator().manual_seed(0))
    src = (src * 255).round() / 255
    vis = net(src.cuda())
    assert torch.isfinite(vis.float()).all(), "vision: non-finite tokens"
    export("vision", net, (src.cuda(),), ["source"], ["vis"])


@torch.no_grad()
def export_source_decoder():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    codebook, decoder = jc.load_source_decoder()
    jc.patch_sdpa()
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, codebook.shape[0], (1, jc.N_TOK), generator=g)
    tg = torch.randn(1, jc.CLIP_LEN, 768, generator=g)
    src = torch.rand(1, 3, 512, 512, generator=g)
    task = torch.tensor([4], dtype=torch.int32)
    export("source_decoder", jc.SourceDecoderNet(codebook, decoder).eval(),
           (codes.int().cuda(), tg.cuda(), src.cuda(), task.cuda()), ["codes", "text_guidance", "source", "task"], ["image"])


@torch.no_grad()
def export_codec(which):
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    codebook, clip, decoder = jc.load_codec()
    jc.patch_sdpa()
    ids = torch.zeros(1, jc.CLIP_LEN, dtype=torch.int32)
    ids[0, :3] = torch.tensor([49406, 320, 49407])     # <start> a <end>, zero padded (open_clip)
    ids = ids.cuda()
    clip_net = jc.ClipTextNet(clip).eval()
    tg = clip_net(ids)
    if which in ("all", "clip_text"):
        export("clip_text", clip_net, (ids,), ["ids"], ["text_guidance"])
    if which in ("all", "decoder"):
        codes = torch.randint(0, codebook.shape[0], (1, jc.N_TOK), generator=torch.Generator().manual_seed(0))
        export("decoder", jc.DecoderNet(codebook, decoder).eval(), (codes.int().cuda(), tg),
               ["codes", "text_guidance"], ["image"])


def export_aux():
    """the random-state tables the host draws from (CPU only) + the backbone's tokenizer"""
    from safetensors import safe_open
    from safetensors.torch import save_file
    from jeveration import config
    ck = torch.load(jc.weights_dir() / "jeveration.pt", map_location="cpu", mmap=True, weights_only=True)
    with safe_open(jc._fetch(config.TATITOK, "model.safetensors"), "pt") as f:
        cb = f.get_tensor("quantize.embedding.weight").float()
    cb = cb.to(torch.float16).float()       # half precision, as Jeveration.set_codebook
    std = (cb - ck["lat_mean"].float().view(1, -1)) / ck["lat_std"].float().view(1, -1)
    ENG.mkdir(parents=True, exist_ok=True)
    save_file({"mask_emb": ck["ema"]["mask_emb"].float().contiguous(), "codebook_std": std.contiguous()},
              str(ENG / "random_state.safetensors"))
    shutil.copy(jc._fetch(config.BACKBONE, "tokenizer.json"), ENG / "tokenizer.json")
    print("wrote", ENG / "random_state.safetensors", ENG / "tokenizer.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all", choices=["all", "decide", "codec", "clip_text", "decoder", "aux", "vision", "decide_i2i",
                                                     "source_decoder", "i2i", "decide_fp8", "decide_i2i_fp8"])
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.which in ("all", "aux"):
        export_aux()
    if a.which in ("all", "codec", "clip_text", "decoder"):
        export_codec("all" if a.which in ("all", "codec") else a.which)
    if a.which in ("all", "decide"):
        export_decide()
    if a.which in ("all", "i2i", "vision"):
        export_vision()
    if a.which in ("all", "i2i", "source_decoder"):
        export_source_decoder()
    if a.which in ("all", "i2i", "decide_i2i"):
        export_decide_i2i()
    if a.which == "decide_fp8":
        export_decide_fp8(False)
    if a.which == "decide_i2i_fp8":
        export_decide_fp8(True)
