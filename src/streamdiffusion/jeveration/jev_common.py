"""Shared pieces of the Jeveration TensorRT export: model loading, LoRA folding, ONNX-friendly re-implementations of the
Qwen3.5 layers (no flash-linear-attention), and the traced wrappers (decide / clip_text / decoder).

Env: JEVERATION_REF (a github.com/Carol-lyh/Jeveration checkout instead of the vendored upstream/),
JEV_WEIGHTS_DIR (holds jeveration.pt and decoder512.pt)."""
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

REF = Path(os.environ.get("JEVERATION_REF") or Path(__file__).resolve().parent / "upstream")
sys.path.insert(0, str(REF))

import torch
import torch.nn as nn
import torch.nn.functional as F

N_TOK = 128
P = 8 + 128 + 9          # chat head + MAX_PROMPT_TOKENS + chat tail
CLIP_LEN = 77
# image-to-image prefix: chat head (to <|vision_start|>) + visual tokens + <|vision_end|> + instruction + chat tail
I2I_HEAD, N_VIS, I2I_MID = 4, 256, 1
I2I_P = I2I_HEAD + N_VIS + I2I_MID + 128 + 9
VIS_GRID = 16             # 512 px / (16 px patches * 2x2 merge)


def weights_dir():
    return Path(os.environ["JEV_WEIGHTS_DIR"])


def load_jeveration(keep_visual=False):
    """Jeveration (language model + LoRA + heads) on cuda, checkpoint loaded, vision tower dropped unless keep_visual"""
    from jeveration.backbone import load_backbone
    from jeveration.model import Jeveration
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lm, visual = load_backbone(None, torch.bfloat16)
    jev = Jeveration(lm, visual)
    if not keep_visual:
        jev.visual = None
    jev = jev.cuda().eval()
    jev.load_weights(str(weights_dir() / "jeveration.pt"))
    return jev


def example_prompt(prompt="a red fox in a snowy forest, golden hour"):
    """a left-padded text-to-image prompt of P tokens -> (ids, mask) int32 [1, P]"""
    from jeveration.backbone import load_text_tokenizer
    from jeveration.prompts import PromptTokenizer
    ptok = PromptTokenizer(load_text_tokenizer(None))
    ids, mask = ptok([prompt])
    out_ids = torch.full((1, P), ptok.pad_id, dtype=torch.int32)
    out_mask = torch.zeros((1, P), dtype=torch.int32)
    out_ids[:, P - ids.shape[1]:] = ids
    out_mask[:, P - ids.shape[1]:] = mask
    return out_ids, out_mask


@torch.no_grad()
def fold_lora(lm):
    """replace every LoRALinear by its base Linear with W += scale * B @ A (fp32 math, rounded once)"""
    from jeveration.backbone import LoRALinear
    todo = [(n, m) for n, m in lm.named_modules() if isinstance(m, LoRALinear)]
    for n, m in todo:
        w = m.base.weight
        w.copy_((w.float() + m.scale * (m.lora_B.float() @ m.lora_A.float())).to(w.dtype))
        parent = lm.get_submodule(n.rsplit(".", 1)[0])
        setattr(parent, n.split(".")[-1], m.base)
    return len(todo)


class _Cfg(dict):
    """attribute access over a JSON config, the subset of OmegaConf TATiTokDecoder reads"""

    def __init__(self, d):
        super().__init__({k: _Cfg(v) if isinstance(v, dict) else v for k, v in d.items()})

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def _fetch(repo_rev, filename):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_rev[0], filename, revision=repo_rev[1])


class _QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class _ClipBlock(nn.Module):
    """open_clip ResidualAttentionBlock (no layer scale)"""

    def __init__(self, d, heads):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d, 4 * d)), ("gelu", _QuickGELU()),
                                              ("c_proj", nn.Linear(4 * d, d))]))

    def forward(self, x, attn_mask):
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False, attn_mask=attn_mask)[0]
        return x + self.mlp(self.ln_2(x))


class ClipText(nn.Module):
    """the open_clip ViT-L-14-336 text tower (QuickGELU) in plain torch, loaded from open_clip_model.safetensors"""

    def __init__(self, width=768, layers=12, heads=12, vocab=49408, ctx=CLIP_LEN):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab, width)
        self.positional_embedding = nn.Parameter(torch.zeros(ctx, width))
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(_ClipBlock(width, heads) for _ in range(layers))
        self.ln_final = nn.LayerNorm(width)
        self.register_buffer("attn_mask", torch.full((ctx, ctx), float("-inf")).triu_(1), persistent=False)

    def load(self, path):
        from safetensors.torch import load_file
        sd = {k: v for k, v in load_file(path).items()
              if not k.startswith("visual.") and k not in ("logit_scale", "text_projection")}
        self.load_state_dict(sd, strict=True)
        return self.eval().requires_grad_(False)


def load_codec():
    """-> (codebook [8192, 64] fp32, CLIP text tower, plain 512-px TA-TiTok decoder), on cuda"""
    from safetensors import safe_open
    from jeveration import config
    from jeveration.tokenizer import load_decoder_weights
    from modeling.modules.blocks import TATiTokDecoder   # on sys.path via jeveration.tokenizer
    cfg = _Cfg(json.load(open(_fetch(config.TATITOK, "config.json"))))
    assert cfg.model.vq_model.num_latent_tokens == config.NUM_CODES
    assert cfg.model.vq_model.codebook_size == config.CODEBOOK_SIZE
    cfg.dataset.preprocessing.crop_size = config.IMAGE_SIZE
    with safe_open(_fetch(config.TATITOK, "model.safetensors"), "pt") as f:
        codebook = f.get_tensor("quantize.embedding.weight").float()
    clip = ClipText().load(_fetch(config.CLIP_TEXT, "open_clip_model.safetensors"))
    decoder = load_decoder_weights(TATiTokDecoder(cfg), str(weights_dir() / "decoder512.pt"))
    return codebook.cuda(), clip.cuda(), decoder.cuda()


def load_source_decoder():
    """-> (codebook [8192, 64] fp32, the 512-px source decoder), on cuda"""
    from safetensors import safe_open
    from jeveration import config
    from jeveration.tokenizer import SourceDecoder, load_decoder_weights
    cfg = _Cfg(json.load(open(_fetch(config.TATITOK, "config.json"))))
    cfg.dataset.preprocessing.crop_size = config.IMAGE_SIZE
    with safe_open(_fetch(config.TATITOK, "model.safetensors"), "pt") as f:
        codebook = f.get_tensor("quantize.embedding.weight").float()
    decoder = load_decoder_weights(SourceDecoder(cfg), str(weights_dir() / "source_decoder512.pt"))
    return codebook.cuda(), decoder.cuda()


def i2i_layout(n_instr, p=I2I_P, grid=VIS_GRID):
    """the static image-to-image prefix for an instruction of n_instr tokens, left padded to p
    -> (first real position, image_pos [p] (visual token index, -1 elsewhere), rotary positions [3, p + N_TOK]),
    the positions of prompts.build_prefix followed by model.decide's text-like continuation"""
    n = I2I_HEAD + N_VIS + I2I_MID + n_instr + 9
    pad = p - n
    assert pad >= 0
    img_pos = torch.full((p,), -1, dtype=torch.int32)
    img_pos[pad + I2I_HEAD:pad + I2I_HEAD + N_VIS] = torch.arange(N_VIS, dtype=torch.int32)
    pos = torch.zeros(3, p + N_TOK, dtype=torch.int32)
    s = I2I_HEAD
    pos[:, pad:pad + s] = torch.arange(s, dtype=torch.int32)
    r = torch.arange(grid, dtype=torch.int32).repeat_interleave(grid)
    c = torch.arange(grid, dtype=torch.int32).repeat(grid)
    pos[0, pad + s:pad + s + N_VIS] = s
    pos[1, pad + s:pad + s + N_VIS] = s + r
    pos[2, pad + s:pad + s + N_VIS] = s + c
    n_after = p - (pad + s + N_VIS)
    pos[:, pad + s + N_VIS:p] = s + grid + torch.arange(n_after, dtype=torch.int32)
    last = s + grid + n_after - 1
    pos[:, p:] = last + 1 + torch.arange(N_TOK, dtype=torch.int32)
    return pad, img_pos, pos


# ---- ONNX-friendly layer implementations -------------------------------------------------------------------------------

def _nocast():
    return torch.autocast("cuda", enabled=False)


_LOWP = [False]
GDR_IMPL = ["chunk"]


def sdpa_lowp(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """MatMul -> Softmax(fp32) -> MatMul in v's dtype: the pattern TensorRT fuses into one attention kernel"""
    assert not is_causal and dropout_p == 0.0 and attn_mask is None
    with _nocast():
        sc = torch.tensor(scale if scale is not None else q.shape[-1] ** -0.5, dtype=q.dtype, device=q.device)
        s = (q * sc) @ k.transpose(-2, -1)
        return torch.softmax(s.float(), -1).to(v.dtype) @ v


def sdpa_fp32(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """flash-equivalent attention: fp32 scores/softmax, probabilities rounded to v's dtype before PV"""
    assert not is_causal and dropout_p == 0.0
    if attn_mask is None and q.dtype != torch.float32 and _LOWP[0]:
        return sdpa_lowp(q, k, v, scale=scale)
    with _nocast():
        s = q.float() @ k.float().transpose(-2, -1)
        s = s * (scale if scale is not None else q.shape[-1] ** -0.5)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                s = s.masked_fill(~attn_mask, -1e9)
            else:
                s = s + attn_mask.float()
        p = torch.softmax(s, -1).to(v.dtype)
        return p @ v


def gated_delta_rule(q, k, v, g, beta, chunk=64):
    """chunked gated delta rule with zero initial state, no data-dependent loops.
    q, k [B, L, H, Dk]; v [B, L, H, Dv]; g, beta [B, L, H] -> [B, L, H, Dv] fp32.
    The per-chunk triangular solve is a block-recursive inverse (log2(chunk) matmul pairs)."""
    with _nocast():
        q = q.float()
        k = k.float()
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q, k, v = (x.float().transpose(1, 2) for x in (q, k, v))
        beta, g = beta.float().transpose(1, 2), g.float().transpose(1, 2)
        b, h, n, dk = k.shape
        dv = v.shape[-1]
        pad = (chunk - n % chunk) % chunk
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
        nc = (n + pad) // chunk
        q = q * dk ** -0.5
        kb, vb = k * beta[..., None], v * beta[..., None]
        q, k, kb, vb = (x.reshape(b, h, nc, chunk, x.shape[-1]) for x in (q, k, kb, vb))
        g = g.reshape(b, h, nc, chunk)
        dev = q.device
        idx = torch.arange(chunk, device=dev)
        tril = (idx[:, None] >= idx[None, :]).float()
        stril = (idx[:, None] > idx[None, :]).float()
        gc = g @ tril.t()                                                   # cumsum along the chunk
        decay = torch.exp((gc[..., :, None] - gc[..., None, :]) * tril) * tril
        a = (kb @ k.transpose(-1, -2)) * decay * stril                      # I + a = unit lower-triangular system
        eye = torch.eye(chunk, device=dev)
        t = eye.expand(b, h, nc, chunk, chunk)
        s = 1
        while s < chunk:
            blk = idx // (2 * s)
            sub = idx // s
            off = ((blk[:, None] == blk[None, :]) & (sub[:, None] != sub[None, :])).float()
            t = t - t @ (a * off) @ t
            s *= 2
        vv = t @ vb
        kcd = t @ (kb * torch.exp(gc)[..., None])
        state = torch.zeros(b, h, dk, dv, device=dev)
        outs = []
        for i in range(nc):
            qi, ki, gi = q[:, :, i], k[:, :, i], gc[:, :, i]
            attn = (qi @ ki.transpose(-1, -2)) * decay[:, :, i]
            v_new = vv[:, :, i] - kcd[:, :, i] @ state
            outs.append((qi * torch.exp(gi)[..., None]) @ state + attn @ v_new)
            if i + 1 < nc:
                glast = gi[..., -1:]
                state = state * torch.exp(glast)[..., None] + (ki * torch.exp(glast - gi)[..., None]).transpose(-1, -2) @ v_new
        o = torch.cat(outs, 2)[:, :, :n]
        return o.transpose(1, 2)


def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """Qwen3_5GatedDeltaNet without fla / causal-conv1d; attention_mask [B, L] zeroes padded inputs (always applied)"""
    x = hidden_states
    if attention_mask is not None:
        x = x * attention_mask[:, :, None].to(x.dtype)
    b, n, _ = x.shape
    qkv = self.in_proj_qkv(x).transpose(1, 2)
    z = self.in_proj_z(x).reshape(b, n, -1, self.head_v_dim)
    beta = self.in_proj_b(x).sigmoid()
    a = self.in_proj_a(x)
    with _nocast():
        w = self.conv1d.weight.float().squeeze(1)                       # [C, K]
        kk = w.shape[-1]
        xp = F.pad(qkv.float(), (kk - 1, 0))
        conv = sum(xp[:, :, j:j + n] * w[:, j:j + 1] for j in range(kk))
        qkv = F.silu(conv).to(qkv.dtype).transpose(1, 2)
    q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(b, n, -1, self.head_k_dim)
    k = k.reshape(b, n, -1, self.head_k_dim)
    v = v.reshape(b, n, -1, self.head_v_dim)
    with _nocast():
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
    r = self.num_v_heads // self.num_k_heads
    if r > 1:
        q = q[:, :, :, None].expand(b, n, q.shape[2], r, q.shape[3]).reshape(b, n, -1, self.head_k_dim)
        k = k[:, :, :, None].expand(b, n, k.shape[2], r, k.shape[3]).reshape(b, n, -1, self.head_k_dim)
    if GDR_IMPL[0] == "recurrent":
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
        with _nocast():
            o, _ = torch_recurrent_gated_delta_rule(q.float(), k.float(), v.float(), g, beta.float(), None, False,
                                                    use_qk_l2norm_in_kernel=True)
    else:
        o = gated_delta_rule(q, k, v, g, beta)
    with _nocast():
        var = o.pow(2).mean(-1, keepdim=True)
        eps = getattr(self.norm, "eps", None) or self.norm.variance_epsilon     # fla / transformers' fallback
        y = o * torch.rsqrt(var + eps) * self.norm.weight.float() * F.silu(z.float())
        y = y.to(x.dtype).reshape(b, n, -1)
    return self.out_proj(y)


def attn_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    """Qwen3_5Attention with fp32 scores; attention_mask: additive fp32 [B, 1, L, L]"""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv
    shp = hidden_states.shape[:-1]
    hs = (*shp, -1, self.head_dim)
    q, gate = torch.chunk(self.q_proj(hidden_states).view(*shp, -1, self.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*shp, -1)
    q = self.q_norm(q.reshape(hs)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hs)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hs).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k, v = repeat_kv(k, self.num_key_value_groups), repeat_kv(v, self.num_key_value_groups)
    o = sdpa_fp32(q, k, v, attention_mask, scale=self.scaling)
    o = o.transpose(1, 2).reshape(*shp, -1)
    o = o * torch.sigmoid(gate)
    return self.o_proj(o), None


def patch_lm_layers():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    mq.Qwen3_5GatedDeltaNet.forward = gdn_forward
    mq.Qwen3_5Attention.forward = attn_forward


def patch_sdpa():
    F.scaled_dot_product_attention = sdpa_fp32
    torch.nn.functional.scaled_dot_product_attention = sdpa_fp32


# ---- traced wrappers -----------------------------------------------------------------------------------------------------

class DecideNet(nn.Module):
    """Jeveration.code_logits (text-to-image, heads_in_autocast=True) over a static left-padded prompt of P tokens"""

    def __init__(self, jev, p=P):
        super().__init__()
        self.jev, self.p = jev, p
        lm = jev.lm
        n = p + N_TOK
        dev = jev.z_pos.device
        pos = torch.arange(n, device=dev).view(1, 1, -1).expand(3, 1, -1)
        dummy = torch.zeros(1, n, 1, dtype=lm.embed_tokens.weight.dtype, device=dev)
        cos, sin = lm.rotary_emb(dummy, pos)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        i = torch.arange(n, device=dev)
        allowed = (i[:, None] >= i[None, :]) | ((i[:, None] >= p) & (i[None, :] >= p))
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("eye", torch.eye(n, dtype=torch.bool, device=dev), persistent=False)

    def forward(self, input_ids, attention_mask, state, t):
        jev, lm = self.jev, self.jev.lm
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = lm.embed_tokens(input_ids.long())
            state = state.float()
            tc = (jev.t_mlp(t) + jev.h_mlp(torch.zeros_like(t)))[:, None]
            c = jev.cond(t)
            tail = (jev.z_in(state) + jev.z_pos + tc).to(emb.dtype)
            m = torch.cat([attention_mask.long(), torch.ones(1, N_TOK, dtype=torch.long, device=emb.device)], 1)
            mf = m.to(emb.dtype)
            allowed = (self.allowed[None, None] & m.bool()[:, None, None, :]) | self.eye[None, None]
            add = torch.zeros(allowed.shape, dtype=torch.float32, device=emb.device).masked_fill(~allowed, -1e9)
            h = torch.cat([emb, tail], 1)
            pe = (self.cos, self.sin)
            for li, layer in enumerate(lm.layers[:lm.config.num_hidden_layers]):
                lin = lm.config.layer_types[li] == "linear_attention"
                h = layer(h, position_embeddings=pe, attention_mask=mf if lin else add, position_ids=None,
                          past_key_values=None, use_cache=False)
            h = lm.norm(h)
            proj, u = jev.head(h[:, -N_TOK:].float(), state, c)
            logits = jev.code_head(proj.float()) + jev.code_wide(u.float())
        return logits.float()


class ClipTextNet(nn.Module):
    """ImageCodec.text_guidance from open_clip token ids [B, 77] -> [B, 77, 768] fp32"""

    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, ids):
        clip = self.clip
        x = clip.token_embedding(ids.long()) + clip.positional_embedding
        for blk in clip.transformer.resblocks:
            x = blk(x, clip.attn_mask)
        return clip.ln_final(x)


class DecoderNet(nn.Module):
    """ImageCodec.decode (plain decoder): codes [B, 128] + text_guidance [B, 77, 768] -> image [B, 3, 512, 512] fp32"""

    def __init__(self, codebook, decoder):
        super().__init__()
        self.register_buffer("codebook", codebook, persistent=False)
        self.decoder = decoder

    def forward(self, codes, text_guidance):
        z = self.codebook[codes.long()].float().permute(0, 2, 1).unsqueeze(2)
        _LOWP[0] = True
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.decoder(z, text_guidance.float()).float()
        finally:
            _LOWP[0] = False


class VisionNet(nn.Module):
    """prompts.vision_tokens for one 512x512 source: source [1, 3, 512, 512] fp32 in [0, 1] (uint8 / 255)
    -> visual tokens [1, 256, 2560] bf16 in raster order"""

    def __init__(self, visual, size=512):
        super().__init__()
        self.visual, self.size = visual, size
        vc = visual.config
        self.p, self.m, self.tp = vc.patch_size, vc.spatial_merge_size, vc.temporal_patch_size
        g = size // self.p
        dev = next(visual.parameters()).device
        self.register_buffer("thw", torch.tensor([[1, g, g]], dtype=torch.long, device=dev), persistent=False)

    def forward(self, source):
        p, m, tp = self.p, self.m, self.tp
        g = self.size // p
        u = torch.round(source.float() * 255.0)                     # the uint8 values back, exactly
        v = u / 127.5 - 1.0
        # prompts.patchify in at most 7 dims (TensorRT's limit is 8)
        v = v.reshape(3, g // m, m, p, g // m, m, p).permute(1, 4, 2, 5, 0, 3, 6)
        v = v.reshape(g * g, 3, 1, p * p).expand(-1, -1, tp, -1).reshape(g * g, 3 * tp * p * p)
        out = self.visual(v.to(self.visual.dtype), grid_thw=self.thw, return_dict=True).pooler_output
        return out.view(1, (g // m) ** 2, -1)


class DecideI2INet(nn.Module):
    """Jeveration.code_logits with an image prefix (image-to-image, heads in fp32) over a static left-padded prefix
    of I2I_P positions: token ids, the visual tokens placed where image_pos >= 0, rotary positions given"""

    def __init__(self, jev, p=I2I_P):
        super().__init__()
        self.jev, self.p = jev, p
        n = p + N_TOK
        dev = jev.z_pos.device
        i = torch.arange(n, device=dev)
        allowed = (i[:, None] >= i[None, :]) | ((i[:, None] >= p) & (i[None, :] >= p))
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("eye", torch.eye(n, dtype=torch.bool, device=dev), persistent=False)

    def forward(self, input_ids, attention_mask, image_pos, vis, position_ids, state, t):
        jev, lm = self.jev, self.jev.lm
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = lm.embed_tokens(input_ids.long())
            ip = image_pos.long()
            v = vis[0][ip[0].clamp(min=0)].to(emb.dtype)[None]
            emb = torch.where((ip >= 0)[..., None], v, emb)
            state = state.float()
            tc = (jev.t_mlp(t) + jev.h_mlp(torch.zeros_like(t)))[:, None]
            c = jev.cond(t)
            tail = (jev.z_in(state) + jev.z_pos + tc).to(emb.dtype)
            m = torch.cat([attention_mask.long(), torch.ones(1, N_TOK, dtype=torch.long, device=emb.device)], 1)
            mf = m.to(emb.dtype)
            allowed = (self.allowed[None, None] & m.bool()[:, None, None, :]) | self.eye[None, None]
            add = torch.zeros(allowed.shape, dtype=torch.float32, device=emb.device).masked_fill(~allowed, -1e9)
            h = torch.cat([emb, tail], 1)
            pe = lm.rotary_emb(h, position_ids.long()[:, None, :])
            for li, layer in enumerate(lm.layers[:lm.config.num_hidden_layers]):
                lin = lm.config.layer_types[li] == "linear_attention"
                h = layer(h, position_embeddings=pe, attention_mask=mf if lin else add, position_ids=None,
                          past_key_values=None, use_cache=False)
            h = lm.norm(h)
            proj, u = jev.head(h[:, -N_TOK:].float(), state, c)
        return jev.code_head(proj.float()) + jev.code_wide(u.float())


class SourceDecoderNet(nn.Module):
    """ImageCodec.decode with a source: codes [B, 128] + text_guidance [B, 77, 768] + source [B, 3, 512, 512] in [0, 1]
    + task id [B] -> image [B, 3, 512, 512] fp32"""

    def __init__(self, codebook, decoder):
        super().__init__()
        self.register_buffer("codebook", codebook, persistent=False)
        self.decoder = decoder

    def forward(self, codes, text_guidance, source, task):
        z = self.codebook[codes.long()].float().permute(0, 2, 1).unsqueeze(2)
        _LOWP[0] = True
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.decoder(z, text_guidance.float(), source.float(), task.long()).float()
        finally:
            _LOWP[0] = False


def example_i2i(instruction="Edit the image: Convert this image into a clean modern anime illustration, keep the "
                            "same composition."):
    """a left-padded image-to-image prefix -> (ids, mask, image_pos [1, I2I_P], positions [3, I2I_P + N_TOK]) int32"""
    from jeveration.backbone import load_text_tokenizer
    from jeveration.prompts import SourcePromptTokenizer
    tok = load_text_tokenizer(None)
    sp = SourcePromptTokenizer(tok)
    assert (len(sp.head_ids), len(sp.mid_ids), len(sp.tail_ids)) == (I2I_HEAD, I2I_MID, 9)
    ins = sp.encode(instruction)
    pad, img_pos, pos = i2i_layout(len(ins))
    row = sp.head_ids + [0] * N_VIS + sp.mid_ids + ins + sp.tail_ids
    ids = torch.full((1, I2I_P), tok.pad_token_id, dtype=torch.int32)
    mask = torch.zeros((1, I2I_P), dtype=torch.int32)
    ids[0, pad:] = torch.tensor(row, dtype=torch.int32)
    mask[0, pad:] = 1
    return ids, mask, img_pos[None], pos
