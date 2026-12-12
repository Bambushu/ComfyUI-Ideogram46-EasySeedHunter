"""Ideogram 4.6 in ComfyUI: reference images, the prompt rewriter and two fixes. A stand-in until ComfyUI supports all of it itself.

ComfyUI's Ideogram 4 model has no reference input. This node adds it, so the standard "Set Reference Latent" node works.
When ComfyUI gains native support: delete this node from the graph, nothing else changes."""
import gc
import json
import math
import os
import warnings

import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from safetensors import safe_open

import comfy.conds
import comfy.latent_formats
import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths
import node_helpers
import nodes
from comfy.ldm.ideogram4.model import IMAGE_POSITION_OFFSET, _split_half_rope_matrix
from comfy.ldm.modules.diffusionmodules.model import AttnBlock
from comfy.patcher_extension import WrappersMP
from comfy.text_encoders.llama import precompute_freqs_cis
from comfy_extras.nodes_textgen import _generate_text
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout


LARGE = 20000                                                       # tokens; a 4 MP final has about 17500


def _ref_tokens(lat):
    """ComfyUI latent (1, 32*2*2, gh, gw), 16 px per cell -> (gh/2 * gw/2, 512), 32 px per token, ordered (row, col, channel)."""
    _, c, gh, gw = lat.shape
    if gh % 2 or gw % 2:
        raise ValueError(f"Ideogram 4.6: reference image is {gw * 16}x{gh * 16}, both sides must be multiples of 32")
    z = lat[0].view(c // 4, 2, 2, gh // 2, 2, gw // 2, 2)           # channel, pi, pj, token row, sub row, token col, sub col
    return z.permute(3, 5, 4, 1, 6, 2, 0).reshape(gh * gw // 4, c * 4), (gh // 2, gw // 2)


def _grid_positions(h, w, start, device):
    r, c = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([torch.zeros_like(r), r, c], -1).reshape(-1, 3) + start


def _forward_with_refs(m, x, timesteps, context, ref_latents, extra, transformer_options, prompt_strength=1.0):
    """Ideogram4Transformer2DModel._forward with the sequence [text, references, image] instead of [text, image]."""
    b, _, gh, gw = x.shape
    dev, dtype, n_text = x.device, x.dtype, context.shape[1]
    toks, pos, start = [], [torch.arange(n_text, device=dev).view(-1, 1).expand(n_text, 3)], n_text
    for lat in ref_latents:
        t, (h, w) = _ref_tokens(lat)
        toks.append(t); pos.append(_grid_positions(h, w, start, dev)); start += max(h, w) + 1
    pos.append(_grid_positions(gh, gw, IMAGE_POSITION_OFFSET, dev))
    e = {k: v.to(dev, dtype) for k, v in extra.items()}
    refs = F.linear(torch.cat(toks).to(dtype), e["ref_latent_proj.weight"], e["ref_latent_proj.bias"]) + e["ref_indicator_delta"]
    n_cond = n_text + refs.shape[0]

    kind = torch.zeros(n_cond + gh * gw, dtype=torch.long, device=dev); kind[n_cond:] = 1
    h = torch.cat([m.llm_cond_proj(m.llm_cond_norm(context)) * prompt_strength, refs.expand(b, -1, -1), m.input_proj(m._img_to_tokens(x))], 1)
    h = h + m.embed_image_indicator(kind, out_dtype=h.dtype)
    adaln = F.silu(m.adaln_proj(m.t_embedding(1.0 - timesteps, dtype=dtype).unsqueeze(1)))
    freqs = _split_half_rope_matrix(precompute_freqs_cis(m.head_dim, torch.cat(pos).transpose(0, 1), m.rope_theta,
                                                         rope_dims=m.mrope_section, interleaved_mrope=True, device=dev))
    for layer in m.layers:
        h = layer(h, None, freqs, adaln, transformer_options=transformer_options)
        if dev.type == "mps" and h.shape[1] > LARGE:                # a Mac keeps every layer's leftovers until it starts swapping
            torch.mps.synchronize()
            torch.mps.empty_cache()
    return -m._tokens_to_img(m.final_layer(h[:, n_cond:], adaln), gh, gw)


def small_blocks(attention, q, k, v, *args, **kwargs):
    """ComfyUI sizes its attention blocks by free memory, up to 20 GB at 16 MP on a Mac. Same maths in blocks of about 1.5 GB. Up to 4 MP nothing changes."""
    n = k.shape[2]
    if n <= LARGE:
        return attention(q, k, v, *args, **kwargs)
    return torch.cat([attention(s, k, v, *args, **kwargs) for s in q.split(2048 * LARGE // n, 2)], 1)


def patch(model, extra, prompt_strength=1.0):
    model = model.clone()
    base = model.model

    def extra_conds(**kwargs):
        out = type(base).extra_conds(base, **kwargs)
        refs = kwargs.get("reference_latents")
        if refs is not None:
            out["ref_latents"] = comfy.conds.CONDList([base.process_latent_in(r) for r in refs])
        return out

    def extra_conds_shapes(**kwargs):                               # lets ComfyUI reserve memory for the references
        refs = kwargs.get("reference_latents")
        return {} if refs is None else {"ref_latents": [1, 128, sum(r.numel() for r in refs) // 128]}

    def wrapper(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        refs = kwargs.pop("ref_latents", None)
        if not refs or context is None:
            return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)
        if attention_mask is not None:
            raise ValueError("Ideogram 4.6: prompts of different lengths can't share a batch when reference images are used")
        if x.device.type == "mps":
            transformer_options = {"optimized_attention_override": small_blocks, **transformer_options}
        return _forward_with_refs(executor.class_obj, x, timesteps, context, refs, extra, transformer_options, prompt_strength)

    model.add_object_patch("extra_conds", extra_conds)
    model.add_object_patch("extra_conds_shapes", extra_conds_shapes)
    model.add_object_patch("memory_usage_factor_conds", ("ref_latents",))
    model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "ideogram46_reference", wrapper)
    return model


REF_KEYS = ("ref_latent_proj.weight", "ref_latent_proj.bias", "reference_latent_indicator.weight")


def model_file(model):
    """The file the model came from: ComfyUI keeps it to reload the model, and the reference weights are in there (it skips them)."""
    init = getattr(model, "cached_patcher_init", None)
    path = init[1][0] if init and init[1] and isinstance(init[1][0], str) else None
    if path is None:
        raise ValueError("Ideogram 4.6: load the model with Ideogram 4.6 Model Loader")
    return path


def read_ref_weights(path):
    with safe_open(path, "pt") as f:
        if not set(REF_KEYS) <= set(f.keys()):
            raise ValueError(f"Ideogram 4.6: {path} has no reference weights, is it ideogram_4.6_int8_convrot or ideogram_4.6_bf16?")
        return {k: f.get_tensor(k) for k in REF_KEYS}


class Ideogram46ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (folder_paths.get_filename_list("diffusion_models"),)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "advanced/loaders"
    DESCRIPTION = ("Load Diffusion Model for Ideogram 4.6. Ideogram adds a fixed offset to every picture token; ComfyUI 0.47 drops it, which costs "
                   "detail and tone. This loader puts it back.")

    def load(self, unet_name):
        model = comfy.sd.load_diffusion_model(folder_paths.get_full_path_or_raise("diffusion_models", unet_name))
        if hasattr(model.model.diffusion_model, "reference_latent_indicator"):
            return (model,)                                         # ComfyUI reads the offset itself: nothing to add
        offset = read_ref_weights(model_file(model))["reference_latent_indicator.weight"][0]
        model.add_patches({"diffusion_model.embed_image_indicator.weight": ("diff", (offset.expand(2, -1).clone(),))}, 1.0)
        return (model,)


class ScaledProj(torch.nn.Module):
    """The text projection, scaled while a reference image is in the batch."""
    def __init__(self, proj, strength):
        super().__init__()
        self.proj, self.strength, self.active = proj, strength, False

    def forward(self, x):
        y = self.proj(x)
        return y * self.strength if self.active else y


def native_strength(model, strength):
    if strength == 1.0:
        return model
    model = model.clone()
    scaled = ScaledProj(model.model.diffusion_model.llm_cond_proj, strength)

    def wrapper(executor, *args, **kwargs):
        scaled.active = bool(kwargs.get("ref_latents"))
        try:
            return executor(*args, **kwargs)
        finally:
            scaled.active = False

    model.add_object_patch("diffusion_model.llm_cond_proj", scaled)
    model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "ideogram46_strength", wrapper)
    return model


class Ideogram46Reference:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
                             "prompt_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "How hard the text pushes when a reference image is used. 1 = the model as released. Lower it if a large final comes out rough or over-sharpened. No effect without a reference."})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "model/patch"
    DESCRIPTION = "Makes Ideogram 4.6 listen to Set Reference Latent. Reads the reference weights from the model file."

    def apply(self, model, prompt_strength=1.0):
        if getattr(model.model.diffusion_model, "ref_latent_proj", None) is not None:
            return (native_strength(model, prompt_strength),)      # ComfyUI reads references itself (after 0.47.0)
        w = read_ref_weights(model_file(model))
        r = w["reference_latent_indicator.weight"].float()
        extra = {"ref_latent_proj.weight": w["ref_latent_proj.weight"], "ref_latent_proj.bias": w["ref_latent_proj.bias"], "ref_indicator_delta": r[1] - r[0]}
        return (patch(model, extra, prompt_strength),)


def ref_size(w, h, max_px):
    """A reference's own size, made smaller only to fit max_px, both sides down to a multiple of 32 (as Ideogram's pipeline does)."""
    s = min(1.0, math.sqrt(max_px / (w * h)))
    return max(256, int(w * s) // 32 * 32), max(256, int(h * s) // 32 * 32)


def resize(image, w, h):
    if image.shape[2] == h and image.shape[1] == w:
        return image
    return comfy.utils.common_upscale(image[..., :3].movedim(-1, 1), w, h, "lanczos", "disabled").movedim(1, -1).clamp(0, 1)


class Ideogram46EditImages:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "vae": ("VAE",), "image_1": ("IMAGE",),
                             "megapixels": ("FLOAT", {"default": 2.0, "min": 0.25, "max": 16.0, "step": 0.25, "tooltip": "Size of the result, in the shape of image 1. Never bigger than image 1 itself."}),
                             "reference_megapixels": ("FLOAT", {"default": 2.0, "min": 0.25, "max": 16.0, "step": 0.25, "tooltip": "Each reference keeps its own size up to this. The model takes about 20 MP of references in total."}),
                             "result_size": (["shape of image 1", "Size box"], {"tooltip": "shape of image 1: for edits. Size box: a new picture in the aspect ratio and megapixels set in the Size box, for references used to make something new."})},
                "optional": {"image_2": ("IMAGE",), "image_3": ("IMAGE",), "width": ("INT", {"forceInput": True}), "height": ("INT", {"forceInput": True})}}

    RETURN_TYPES = ("CONDITIONING", "INT", "INT", "IMAGE")
    RETURN_NAMES = ("conditioning", "width", "height", "image_1")
    FUNCTION = "apply"
    CATEGORY = "conditioning"
    DESCRIPTION = ("Up to three reference images for an Ideogram 4.6 edit: \"image 1\", \"image 2\", \"image 3\" in the instruction. "
                   "Each is sized for the model and added as a reference; width and height give the result the shape of image 1.")

    def apply(self, conditioning, vae, image_1, megapixels, reference_megapixels, result_size="shape of image 1", image_2=None, image_3=None, width=None, height=None):
        images = [i for i in (image_1, image_2, image_3) if i is not None]
        sizes = [ref_size(i.shape[2], i.shape[1], reference_megapixels * 2 ** 20) for i in images]
        tokens = sum(w * h // 1024 for w, h in sizes)
        if tokens > 20480:                                          # Ideogram's limit for all references together
            sizes = [ref_size(w, h, w * h * 20480 / tokens) for w, h in sizes]
        for image, (w, h) in zip(images, sizes):
            latent = vae.encode(resize(image, w, h)[..., :3])
            conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": [latent]}, append=True)
        if result_size == "Size box":
            if width is None or height is None:
                raise ValueError("Ideogram 4.6: result_size is Size box, but no width and height are connected")
            return (conditioning, width, height, image_1)
        w, h = image_1.shape[2], image_1.shape[1]
        s = min(1.0, math.sqrt(megapixels * 2 ** 20 / (w * h)))
        return (conditioning, max(256, round(w * s / 32) * 32), max(256, round(h * s / 32) * 32), image_1)


def to_lab(rgb):
    """sRGB 0-255 -> CIE Lab (D65), as OpenCV does it."""
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]]).T
    xyz /= np.array([0.950456, 1.0, 1.088754])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def from_lab(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.950456, 1.0, 1.088754])
    c = xyz @ np.linalg.inv(np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])).T
    c = np.clip(c, 0, 1)
    return np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, c * 12.92) * 255


def snapback(out, ref, change=15.0, blur=8.0, feather=60.0):
    """Ideogram's diff_snapback: the pixels the edit did not change come back from the original, with a soft edge and matched shade."""
    d = gaussian_filter(np.abs(out - ref).mean(-1), blur)
    core = d >= change
    if not core.any():
        return ref
    dist = distance_transform_edt(~core)
    a = np.clip(1.0 - dist / feather, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    ring = (dist <= feather) & ~core
    if ring.sum() > 50:
        lo, lr = to_lab(out), to_lab(ref)
        lo += lr[ring].mean(0) - lo[ring].mean(0)
        out = from_lab(lo)
    a = a[..., None]
    return ref * (1 - a) + out * a


class Ideogram46KeepUnchanged:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"edited": ("IMAGE",), "original": ("IMAGE",),
                             "keep_unchanged": ("BOOLEAN", {"default": True, "tooltip": "On: what the edit did not change is copied back from the original, so it stays exactly the same. Off: the model's own pixels everywhere."}),
                             "change_threshold": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 100.0, "step": 1.0, "tooltip": "How different a spot must be (0-255) to count as edited. Lower keeps more of the edit."})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply"
    CATEGORY = "image"
    DESCRIPTION = "Ideogram's snapback: puts the untouched parts of the original back after an edit, with a soft edge and the shade matched."

    def apply(self, edited, original, keep_unchanged, change_threshold):
        h, w = edited.shape[1], edited.shape[2]
        if not keep_unchanged or abs(math.log(w / h * original.shape[1] / original.shape[2])) > 0.02:
            return (edited,)                                        # another shape than the original: a new picture, nothing to keep
        ref = resize(original[:1], w, h)[0].float().cpu().numpy() * 255
        outs = [snapback(e.float().cpu().numpy() * 255, ref, change_threshold) for e in edited[..., :3]]
        return (torch.from_numpy(np.stack(outs).clip(0, 255).astype(np.float32) / 255),)


def raw_last_layer(clip):
    """Ideogram reads the encoder's last layer before the final norm. ComfyUI 0.47.0 gets that right for the text-only encoder file, but
    the full one (vision + text generation) hands over the normed layer. Only this copy of the encoder changes; text generation needs the norm."""
    name = getattr(clip.cond_stage_model, "clip", None)
    if not hasattr(getattr(getattr(clip.cond_stage_model, name or "", None), "transformer", None), "visual"):
        return clip                                                 # text-only file: already right
    clip = clip.clone()
    clip.patcher.add_object_patch(f"{name}.transformer.model.norm", torch.nn.Identity())
    return clip


class Ideogram46TextEncoder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "apply"
    CATEGORY = "model/patch"
    DESCRIPTION = "Gives Ideogram the text features it was trained on. Put it between the text encoder and CLIP Text Encode, not before Generate Text."

    def apply(self, clip):
        return (raw_last_layer(clip),)


def sliced_attention(q, k, v, limit=2 ** 28):
    """The VAE's attention over all H*W cells, a slice of queries at a time. Same result; a Mac refuses the 4 MP version in one piece."""
    shape = q.shape
    q, k, v = (t.flatten(2).transpose(1, 2).unsqueeze(1).contiguous() for t in (q, k, v))
    step = max(1, limit // k.shape[2])
    return torch.cat([F.scaled_dot_product_attention(s, k, v) for s in q.split(step, 2)], 2).squeeze(1).transpose(1, 2).reshape(shape)


def conv_strips(conv, xs, norm=None, scale=1):
    """conv(silu(norm(x))) for a picture cut into rows: the norm is measured over the whole picture and every strip borrows a row from its neighbours."""
    if norm is not None:
        size = sum(x.shape[2] for x in xs)
        mean = sq = 0.0
        for x in xs:
            g = x.reshape(norm.num_groups, -1).float()
            mean, sq = mean + g.mean(1).cpu().double() * x.shape[2] / size, sq + g.square().mean(1).cpu().double() * x.shape[2] / size
        per = norm.num_channels // norm.num_groups
        scl = (sq - mean ** 2 + norm.eps).rsqrt()
        wide = lambda t: t.repeat_interleave(per).float().to(xs[0].device)
        w = norm.weight.to(xs[0].device).float() * wide(scl)
        b = (norm.bias.to(xs[0].device).float() - w * wide(mean)).view(1, -1, 1, 1)
        w = w.view(1, -1, 1, 1)
    out = []
    for i, x in enumerate(xs):
        x = torch.cat([*([xs[i - 1][:, :, -1:]] if i else []), x, *([xs[i + 1][:, :, :1]] if i + 1 < len(xs) else [])], 2)
        if norm is not None:
            x = F.silu((x.float() * w + b).to(x.dtype))
        if scale > 1:
            x = F.interpolate(x, scale_factor=scale, mode="nearest")
        x = conv(x)
        top = scale if i else 0
        out.append(x[:, :, top:x.shape[2] - (scale if i + 1 < len(xs) else 0)].clone())
    return out


def decode_strips(d, z):
    """ComfyUI's decoder with the picture in strips from the first upsampling on. Same result as one piece, a fraction of the memory."""
    h = d.mid.block_2(d.mid.attn_1(d.mid.block_1(d.conv_in(z), None)), None)
    xs = [s.clone() for s in h.split(32, 2)]
    del h
    for i in reversed(range(d.num_resolutions)):
        for block in d.up[i].block:
            hs = conv_strips(block.conv2, conv_strips(block.conv1, xs, block.norm1), block.norm2)
            for j, h in enumerate(hs):
                xs[j] = (xs[j] if block.in_channels == block.out_channels else block.nin_shortcut(xs[j])) + h
                hs[j] = None
        if i:
            xs = conv_strips(d.up[i].upsample.conv, xs, scale=2)
    return torch.cat(conv_strips(d.conv_out, xs, d.norm_out), 2)


class Ideogram46VAE:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "apply"
    CATEGORY = "model/patch"
    DESCRIPTION = "Lets a Mac decode large pictures without tiles, so there are no tone shifts between them. Put it between the VAE loader and VAE Decode."

    def apply(self, vae):
        blocks = [m for m in vae.first_stage_model.modules() if isinstance(m, AttnBlock)]
        if not blocks:
            raise ValueError("Ideogram 4.6: this VAE has no attention block to slice, is it the Ideogram 4.6 VAE?")
        for m in blocks:                                            # same maths, so changing the loaded VAE itself is harmless
            m.optimized_attention = sliced_attention
        decoder = vae.first_stage_model.decoder
        decoder.forward = lambda z, **kwargs: decode_strips(decoder, z)
        return (vae,)


STATS = os.path.join(os.path.dirname(__file__), "ideogram46_latent_stats.safetensors")


class Ideogram46VAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": (folder_paths.get_filename_list("vae"),)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = "advanced/loaders"
    DESCRIPTION = ("Load VAE for Ideogram 4.6: the FLUX.2 VAE with Ideogram's own latent statistics (256 numbers, shipped with this node). "
                   "With FLUX.2's own statistics every picture comes out too dark.")

    def load(self, vae_name):
        vae = nodes.VAELoader().load_vae(vae_name)[0]
        if hasattr(comfy.latent_formats, "Ideogram46"):
            return (vae,)                                           # ComfyUI converts the latents itself (after 0.47.0): stock VAE
        ideogram_stats(vae.patcher)
        init = vae.patcher.cached_patcher_init                      # ComfyUI may rebuild the VAE from its file (multi-GPU): keep the stats then too
        if init:
            vae.patcher.cached_patcher_init = (load_vae_patcher, *init[1:])
        return (vae,)


def ideogram_stats(patcher):
    bn = getattr(patcher.model, "bn", None)
    if bn is None:
        raise ValueError("Ideogram 4.6: this is not the FLUX.2 VAE (flux2-vae.safetensors)")
    stats = comfy.utils.load_torch_file(STATS, safe_load=True)
    bn.running_mean, bn.running_var = stats["running_mean"], stats["running_var"]   # new tensors: the loaded ones can be the file itself, read only
    return patcher


def load_vae_patcher(*args, **kwargs):
    return ideogram_stats(comfy.sd.load_vae_patcher(*args, **kwargs))


TE_NAMES = {"model.language_model.": "model.", "model.visual.": "visual.", "lm_head.": "model.lm_head."}    # file -> ComfyUI
LORA_PREFIXES = ("text_encoders.transformer.", "text_encoders.qwen3vl_8b.transformer.")   # Ideogram's Magic Prompt LoRA, older copies of it


def te_name(k):
    return next((new + k[len(old):] for old, new in TE_NAMES.items() if k.startswith(old)), k)


def unpack(te, names, k, device):
    """One weight as plain numbers: int8_convrot (rotated int8 + one scale per row) or fp8 times its scale."""
    t, base = te.get_tensor(k).to(device), k.removesuffix("weight")
    if not (k.endswith(".weight") and base + "weight_scale" in names):
        return t
    scale = te.get_tensor(base + "weight_scale").to(device)
    quant = json.loads(bytes(te.get_tensor(base + "comfy_quant").tolist())) if base + "comfy_quant" in names else {}
    if quant.get("format") == "int8_tensorwise":
        params = TensorWiseINT8Layout.Params(scale=scale, orig_dtype=torch.bfloat16, orig_shape=tuple(t.shape), is_weight=True,
                                             convrot=quant.get("convrot", False), convrot_groupsize=quant.get("convrot_groupsize", 256))
        return TensorWiseINT8Layout.dequantize(t, params).float()
    return t.float() * scale.float()


def merged_weights(te_path, lora_path, device):
    """(file name, weight) one at a time: unpacked, rewriter added, bf16. Unpacking once here is what makes text generation fast on a Mac."""
    with safe_open(te_path, "pt") as te, safe_open(lora_path, "pt") as lora:
        names, lnames, used = set(te.keys()), set(lora.keys()), 0
        prefix = next((p for p in LORA_PREFIXES if any(n.startswith(p) for n in lnames)), LORA_PREFIXES[0])
        for k in sorted(names):
            if k.endswith((".weight_scale", ".comfy_quant")):
                continue
            t, base = unpack(te, names, k, device), k.removesuffix("weight")
            a = f"{prefix}{te_name(base)}lora_A.weight"
            has_lora = k.endswith(".weight") and a in lnames
            if has_lora:
                down = lora.get_tensor(a).float().to(device)
                up = lora.get_tensor(a.replace("lora_A", "lora_B")).float().to(device)
                strength = lora.get_tensor(a.replace("lora_A.weight", "alpha")).item() / down.shape[0]
                t = t.to(device, torch.float32) + up @ down * strength
                used += 1
            yield k, t.to(device, torch.bfloat16)
        if used != sum(k.endswith("lora_A.weight") for k in lnames):
            raise ValueError("Ideogram 4.6: the rewriter LoRA does not fit this text encoder")


def load_rewriter(te_path, lora_path, device):
    with safe_open(te_path, "pt") as f:                             # shapes only: ComfyUI builds an empty model, the weights go in after
        shapes = {k: torch.empty(f.get_slice(k).get_shape(), dtype=torch.bfloat16, device="meta")
                  for k in f.keys() if not k.endswith((".weight_scale", ".comfy_quant"))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                             # "copying to a meta parameter is a no-op": intended
        clip = comfy.sd.load_text_encoder_state_dicts([shapes], clip_type=comfy.sd.CLIPType.IDEOGRAM4, disable_dynamic=True, model_options={
            "load_device": device, "offload_device": device, "initial_device": torch.device("meta"), "dtype": torch.bfloat16})
    te = getattr(clip.cond_stage_model, clip.cond_stage_model.clip).transformer
    te.load_state_dict({te_name(k): v for k, v in merged_weights(te_path, lora_path, device)}, strict=False, assign=True)
    empty = [n for n, t in [*clip.cond_stage_model.named_parameters(), *clip.cond_stage_model.named_buffers()] if t.is_meta and ".transformer." in n]
    if empty:
        raise ValueError(f"Ideogram 4.6: the text encoder file lacks {empty[:3]}")
    for m in clip.cond_stage_model.modules():                       # what is left has nothing to do with text generation
        for n, p in list(m._parameters.items()):
            if p is not None and p.is_meta:
                m._parameters[n] = torch.nn.Parameter(torch.zeros(p.shape, dtype=p.dtype, device=device), requires_grad=False)
    return clip


ASPECTS = ((2, 3), (3, 2), (3, 4), (4, 3), (9, 16), (16, 9), (21, 9), (1, 1))


def clean_caption(data):
    """What Ideogram does with the rewriter's answer: no aspect ratio, no boxes, element keys in the trained order."""
    data.pop("aspect_ratio", None)
    comp = data.get("compositional_deconstruction")
    if isinstance(comp, dict) and isinstance(comp.get("elements"), list):
        order = ("type", "text", "desc", "color_palette")
        comp["elements"] = [{k: e[k] for k in (*order, *e) if k in e and k != "bbox"} if isinstance(e, dict) else e for e in comp["elements"]]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class Ideogram46Rewriter:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": (folder_paths.get_filename_list("text_encoders"),), "rewriter": (folder_paths.get_filename_list("loras"),),
            "prompt": ("STRING", {"forceInput": True}), "brief_instructions": ("STRING", {"forceInput": True}),
            "caption_instructions": ("STRING", {"forceInput": True}), "width": ("INT", {"forceInput": True}), "height": ("INT", {"forceInput": True}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2 ** 64 - 1})}, "hidden": {"node_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("caption",)
    FUNCTION = "rewrite"
    CATEGORY = "text"
    DESCRIPTION = ("Ideogram's own two rewriting steps (Magic Prompt): prompt -> brief -> caption. On a Mac it unpacks the text encoder once and holds about "
                   "17 GB while it writes; on NVIDIA it adds the LoRA the normal ComfyUI way. Either way it gives the memory back before the picture starts. "
                   "Runs again only when the prompt, shape or seed changes.")

    def rewrite(self, text_encoder, rewriter, prompt, brief_instructions, caption_instructions, width, height, seed, node_id=None):
        mm = comfy.model_management
        a, b = min(ASPECTS, key=lambda r: abs(math.log(width / height * r[1] / r[0])))
        mm.unload_all_models()
        te_path, lora_path, device = (folder_paths.get_full_path_or_raise("text_encoders", text_encoder),
                                      folder_paths.get_full_path_or_raise("loras", rewriter), mm.get_torch_device())
        if device.type == "mps":
            clip = load_rewriter(te_path, lora_path, device)
        else:                                                       # NVIDIA: the int8 file stays int8, the LoRA goes on top
            clip = comfy.sd.load_clip([te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
            clip = comfy.sd.load_lora_for_models(None, clip, comfy.utils.load_torch_file(lora_path, safe_load=True), 0, 1.0)[1]

        def write(instructions, text):
            tokens = clip.tokenize(f"Aspect ratio: {a}:{b}\nPrompt: {text}", skip_template=False, min_length=1, thinking=False, system_prompt=instructions)
            out = _generate_text(clip, tokens, node_id, do_sample=True, max_length=4096, temperature=0.7, top_k=20, top_p=0.8, min_p=0.0,
                                 repetition_penalty=1.0, presence_penalty=0.0, seed=seed)
            try:
                return json.loads(out[out.index("{"):out.rindex("}") + 1])
            except ValueError:
                raise ValueError(f"Ideogram 4.6: the rewriter did not finish its text, try another rewriter seed. It wrote: {out[:300]}")

        try:
            caption = write(caption_instructions, write(brief_instructions, prompt)["prompt"])
        finally:
            mm.unload_model_and_clones(clip.patcher)
            del clip, write
            gc.collect()
            mm.soft_empty_cache()
        return (clean_caption(caption),)


NODE_CLASS_MAPPINGS = {"Ideogram46ModelLoader": Ideogram46ModelLoader, "Ideogram46VAELoader": Ideogram46VAELoader, "Ideogram46Reference": Ideogram46Reference, "Ideogram46TextEncoder": Ideogram46TextEncoder, "Ideogram46VAE": Ideogram46VAE,
                       "Ideogram46Rewriter": Ideogram46Rewriter, "Ideogram46EditImages": Ideogram46EditImages, "Ideogram46KeepUnchanged": Ideogram46KeepUnchanged}
NODE_DISPLAY_NAME_MAPPINGS = {"Ideogram46ModelLoader": "Ideogram 4.6 Model Loader", "Ideogram46VAELoader": "Ideogram 4.6 VAE Loader", "Ideogram46Reference": "Ideogram 4.6 Reference Support", "Ideogram46TextEncoder": "Ideogram 4.6 Text Encoder Fix",
                              "Ideogram46VAE": "Ideogram 4.6 VAE Fix (Mac)", "Ideogram46Rewriter": "Ideogram 4.6 Prompt Rewriter",
                              "Ideogram46EditImages": "Ideogram 4.6 Edit Images", "Ideogram46KeepUnchanged": "Ideogram 4.6 Keep Unchanged Pixels"}
