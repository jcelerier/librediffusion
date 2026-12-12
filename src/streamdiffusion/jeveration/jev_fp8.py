"""FP8 (e4m3 weights + activations, modelopt) for the decide / decide_i2i graphs.

Only the backbone's MLP Linears from layer FIRST_LAYER on are FP8; everything else (attention / linear-attention
projections, the first layers, image head, code heads, embeddings, delta rule) keeps the bf16 / fp32 graph. Calibration: realistic prompts with
random states (text-to-image), and source images through every image-to-image task (image-to-image).
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import torch

import jev_common as jc

FP8_LINEAR = re.compile(r"jev\.lm\.layers\.(\d+)\.mlp\.(gate|up|down)_proj")
FIRST_LAYER = {"decide": 3, "decide_i2i": 3}


def selected(name, graph):
    m = FP8_LINEAR.fullmatch(name)
    return bool(m) and int(m.group(1)) >= FIRST_LAYER[graph]

CALIB_PROMPTS = [
    "a golden retriever puppy playing in autumn leaves", "a snowy mountain peak at sunrise, dramatic clouds",
    "a cozy coffee shop interior with warm lighting", "an astronaut riding a horse on the moon",
    "a close-up photo of a hummingbird drinking nectar", "a medieval castle on a cliff above a stormy sea",
    "a bowl of fresh fruit on a marble countertop", "a watercolor painting of a lighthouse",
    "a cyberpunk street market in the rain, neon signs", "a portrait of a young woman with freckles, natural light",
    "a vintage red car parked on a cobblestone street", "a tropical beach with palm trees and turquoise water",
    "an owl perched on a branch at night, full moon", "a steaming cup of tea next to an open book",
    "a field of sunflowers under a blue sky", "a minimalist living room with large windows",
    "a dragon flying over a burning village, fantasy art", "a plate of sushi on a black slate",
    "a child flying a kite on a windy hill", "an old wooden boat on a calm lake at dusk",
    "a city skyline reflected in a river at night", "a tabby cat sleeping on a windowsill",
    "a bustling Tokyo crosswalk from above", "a bouquet of roses in a glass vase, studio photo",
    "a desert landscape with sand dunes and a camel caravan", "an oil painting of a farmhouse in the countryside",
    "a robot reading a newspaper in a park", "a waterfall in a lush green jungle",
    "a chef cooking pasta in a busy restaurant kitchen", "a pencil sketch of an elderly man's face",
    "a hot air balloon festival over green hills", "a glass of red wine on a wooden table, bokeh background",
]
CAPTIONS = ["a man walking down a city street, cinematic photo", "a quiet street at dusk with warm lights",
            "a person standing outside, natural light", "an urban scene, detailed photograph"]
I2I_TASKS = ["anime", "ghibli", "watercolor", "colorize", "hed", "depth"]


def random_state_tables(jev):
    """(mask_emb [64], codebook_std [8192, 64]) on cuda, as export_aux writes them"""
    from safetensors import safe_open
    from jeveration import config
    ck = torch.load(jc.weights_dir() / "jeveration.pt", map_location="cpu", mmap=True, weights_only=True)
    with safe_open(jc._fetch(config.TATITOK, "model.safetensors"), "pt") as f:
        cb = f.get_tensor("quantize.embedding.weight").float().to(torch.float16).float()
    std = (cb - ck["lat_mean"].float().view(1, -1)) / ck["lat_std"].float().view(1, -1)
    return ck["ema"]["mask_emb"].float().cuda(), std.cuda()


def _state(tables, seed):
    from jeveration.random_state import sample_random_state
    g = torch.Generator(device="cuda").manual_seed(seed)
    return sample_random_state(tables[0], tables[1], 1, g)


def t2i_calib(tables, prompts=CALIB_PROMPTS):
    """DecideNet argument tuples"""
    from jeveration.backbone import load_text_tokenizer
    from jeveration.prompts import PromptTokenizer
    ptok = PromptTokenizer(load_text_tokenizer(None))
    out = []
    for i, p in enumerate(prompts):
        ids, mask = ptok([p])
        oi = torch.full((1, jc.P), ptok.pad_id, dtype=torch.int32)
        om = torch.zeros((1, jc.P), dtype=torch.int32)
        oi[:, jc.P - ids.shape[1]:] = ids
        om[:, jc.P - ids.shape[1]:] = mask
        s, t = _state(tables, 1000 + i)
        out.append((oi.cuda(), om.cuda(), s.float(), t.float()))
    return out


def source_images(paths):
    """image files -> uint8 [512, 512, 3] (shorter side to 512, centre crop)"""
    from jeveration.images import load_square
    return [load_square(p) for p in paths]


@torch.no_grad()
def i2i_calib(visual, tables, images):
    """DecideI2INet argument tuples: every image through every task (hed / depth on their annotator maps)"""
    from jeveration.annotators import structure_map
    from jeveration.backbone import load_text_tokenizer
    from jeveration.images import to_gray
    from jeveration.pipeline import i2i_texts
    from jeveration.prompts import SourcePromptTokenizer, vision_tokens
    tok = load_text_tokenizer(None)
    sp = SourcePromptTokenizer(tok)
    out, k = [], 0
    for fr in images:
        for task in I2I_TASKS:
            src = to_gray(fr) if task == "colorize" else structure_map(fr, task, "cuda") if task in ("hed", "depth") else fr
            vis, _ = vision_tokens(visual, torch.from_numpy(np.ascontiguousarray(src)[None]).cuda())
            ii = sp.encode(i2i_texts(task, CAPTIONS[k % len(CAPTIONS)])[0])
            pad, img_pos, pos = jc.i2i_layout(len(ii))
            row = sp.head_ids + [0] * jc.N_VIS + sp.mid_ids + ii + sp.tail_ids
            ids = torch.full((1, jc.I2I_P), tok.pad_token_id, dtype=torch.int32)
            mask = torch.zeros((1, jc.I2I_P), dtype=torch.int32)
            ids[0, pad:] = torch.tensor(row, dtype=torch.int32)
            mask[0, pad:] = 1
            s, t = _state(tables, 3000 + k)
            out.append((ids.cuda(), mask.cuda(), img_pos[None].cuda(), vis.bfloat16(), pos.cuda(), s.float(), t.float()))
            k += 1
    return out


@torch.no_grad()
def render_sources(jev, tables, n=8):
    """n text-to-image renders of the bf16 reference graph (uint8 [512, 512, 3]): image-to-image calibration
    sources when no images are given. Call before quantizing."""
    net = jc.DecideNet(jev).eval()
    codebook, clip, decoder = jc.load_codec()
    dec, clip_net = jc.DecoderNet(codebook, decoder).eval(), jc.ClipTextNet(clip).eval()
    prompts = CALIB_PROMPTS[::max(1, len(CALIB_PROMPTS) // n)][:n]
    imgs = []
    g = torch.Generator(device="cuda").manual_seed(7)
    for args, p in zip(t2i_calib(tables, prompts), prompts):
        logits = net(*args)
        codes = torch.multinomial(torch.softmax(logits[0].float(), -1), 1, generator=g).view(1, -1).int()
        tg = clip_net(_clip_ids(p))
        img = dec(codes, tg)[0].clamp(0, 1)
        imgs.append((img * 255).round().byte().permute(1, 2, 0).cpu().numpy())
    del dec, clip_net, codebook, clip, decoder
    torch.cuda.empty_cache()
    return imgs


def _clip_ids(text):
    """open_clip ids: SOT + text + EOT, cut to 77 with EOT last, zero padded (same BPE as OpenAI CLIP)"""
    from transformers import CLIPTokenizer
    ids = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")(text)["input_ids"]
    ids = ids[:jc.CLIP_LEN - 1] + [ids[-1]] if len(ids) > jc.CLIP_LEN else ids
    out = torch.zeros(1, jc.CLIP_LEN, dtype=torch.int32)
    out[0, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return out.cuda()


def quantize(net, calib, graph):
    """FP8-quantize net in place (modelopt, dequant path bf16), calibrated on calib (argument tuples); keeps every
    quantizer outside the selected Linears disabled -> number of FP8 Linears"""
    import modelopt.torch.quantization as mtq
    from streamdiffusion.acceleration.tensorrt.fp8_quantize import fp8_quant_cfg

    def loop(m):
        for a in calib:
            m(*a)

    mtq.quantize(net, fp8_quant_cfg("BFloat16"), loop)
    keep = {n for n, m in net.named_modules()
            if isinstance(m, torch.nn.Linear) and selected(n, graph)
            and getattr(getattr(m, "weight_quantizer", None), "is_enabled", False)}
    for n, m in net.named_modules():
        if type(m).__name__ == "TensorQuantizer" and m.is_enabled and n.rsplit(".", 1)[0] not in keep:
            m.disable()
    print(f"[fp8] {len(keep)} FP8 Linears")
    return len(keep)
