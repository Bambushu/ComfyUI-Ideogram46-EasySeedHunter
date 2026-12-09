# Ideogram 4.6 Easy Seed Hunter for ComfyUI

Hunt small, finish big. Make 4 quick previews, pick one, and render that same picture at up to 8 MP. There is one workflow for NVIDIA and one for Apple Silicon. The NVIDIA version runs on a 12 GB RTX 3060.

This repo has the two workflows and the four small nodes they need. It is a community project, not an official Ideogram release.

## Install
1. Update ComfyUI to 0.47.0 or newer.
2. Clone this repo into `custom_nodes` and restart ComfyUI. There is nothing to pip install.
   ```bash
   git clone https://github.com/Bambushu/ComfyUI-Ideogram46-EasySeedHunter
   ```
3. Open the workflow for your machine from `example_workflows`.
4. Download the four model files below. ComfyUI lists them when you open the workflow.

## Model files
Ideogram's own ComfyUI files from [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy). Mac and NVIDIA use the same four. The repo is gated: log in to Hugging Face and accept Ideogram's terms on that page first, then the links work.

| Folder in `models/` | File | Size |
|---|---|---|
| `diffusion_models` | [`ideogram_4.6_int8_convrot.safetensors`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/diffusion_models/ideogram_4.6_int8_convrot.safetensors) | 9.6 GB |
| `text_encoders` | [`qwen3vl_8b_int8_convrot.safetensors`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors) | 9.4 GB |
| `loras` | [`qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors) (the prompt rewriter) | 840 MB |
| `vae` | [`flux2-vae.safetensors`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/vae/flux2-vae.safetensors) | 336 MB |

## How to use
1. Write your prompt. Put text that must be readable in "double quotes".
2. Pick the aspect ratio and the megapixels of the final. Do this first: another size gives another picture.
3. Set the number next to Run to 4 and press Run.
4. Type the seed of your favourite into **seed** (it is in the file name) and set it to *fixed*.
5. Click the title **3 · FINAL**, press Ctrl+M, set the number next to Run to 1 and press Run.

The same seed at a bigger size gives a different picture. That is why the final takes your pick as a reference image and renders it again.

## Speed
One run per row, 2:3 portrait, Ideogram's int8_convrot files.

| | RTX 3060 12 GB | M5 Pro 48 GB |
|---|---|---|
| First preview, with the prompt rewriter | 85 s | 3.5 min |
| Next preview, same prompt | 15 s | about 75 s |
| 4 MP final, whole run from cold | about 3 min | about 11 min (final alone 7 min) |
| 8 MP final, whole run from cold | about 7 min | roughly 20 min (estimate) |
| Peak memory | 11.5 GB on the card, 19 GB RAM | 23 GB |

Previews are a quarter of the final size, so the preview times are for a 4 MP final. The Mac's next-preview and 8 MP times are worked out from its measured speed per step, not timed whole. 16 MP is experimental: my one full 16 MP render, on the Mac, had a visible seam and missing letters. I have not tested a PC with 16 GB of RAM or a Mac with less than 48 GB.

## The nodes
- **Model Loader**: Ideogram 4.6 adds a fixed offset to every picture token. ComfyUI 0.47 leaves it out, which costs detail and tone. This loader puts it back.
- **VAE Loader**: the FLUX.2 VAE with Ideogram 4.6's own latent statistics (256 numbers, shipped in this repo). With FLUX.2's own statistics every picture comes out too dark.
- **Reference Support**: makes ComfyUI's own *Set Reference Latent* node work with Ideogram 4.6. It reads the reference weights from the model file. `prompt_strength` softens the text when a large final comes out too sharp.
- **Prompt Rewriter**: Ideogram's own two rewriting steps (Magic Prompt). It frees its memory before the picture starts.
- **Text Encoder Fix**: ComfyUI 0.47.0 hands over the last layer of the full Qwen3-VL file after its final norm, and Ideogram expects it before. Without the fix the details of the picture change.
- **VAE Fix (Mac)**: decodes large pictures without tiles, so there are no tone shifts between them.

ComfyUI's own code after 0.47.0 handles the offset, the latent statistics and references itself. The loaders and Reference Support see that and step aside, so the workflow runs on both (tested on a Mac against ComfyUI master of 9 December 2026).

On a Mac, with the same caption and noise, the 4 MP final differs from a render by Ideogram's own code by 6.5 out of 255 on average: the same picture, with the small differences int8 rounding brings (one picture compared).

## Good to know
- Small secondary text can come out as gibberish. Pick the preview with the cleanest text, because mistakes carry over into the final.
- The model likes to add signs and logos. "There is no other text anywhere in the picture" helps.
- Keep words like "crisp", "sharp" and "pores" out of the final's instruction. They get overdone at large sizes.

## Credits
Ideogram made the model and the prompt rewriter. ComfyUI's built-in Ideogram 4 support does most of the work here. The node code is MIT. The weights are under Ideogram's own licence.
