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
4. Press **Download all** when ComfyUI reports missing models. It skips `ideogram46_reference` while the Final group is off, so get that one from the list below.

## Model files
All from [bambushu/Ideogram-4.6-ComfyUI](https://huggingface.co/bambushu/Ideogram-4.6-ComfyUI), converted from Ideogram's fp8 release.

| Folder in `models/` | Mac | NVIDIA |
|---|---|---|
| `diffusion_models` | `ideogram46_fp8` (9.3 GB) | `ideogram46_int8` (9.3 GB) |
| `text_encoders` | `ideogram46_qwen3vl_8b_fp8` (10 GB) | `ideogram46_qwen3vl_8b_int8` (10.4 GB) |
| prompt rewriter | `loras/ideogram46_prompt_rewriter` (1.7 GB) | `text_encoders/ideogram46_qwen3vl_8b_rewriter_int8` (10.4 GB) |
| `model_patches` | `ideogram46_reference` (9 MB) | same file |
| `vae` | `ideogram46_vae` (168 MB) | same file |

The fp8 files do not run on NVIDIA cards in ComfyUI. Use the int8 ones there.

## How to use
1. Write your prompt. Put text that must be readable in "double quotes".
2. Pick the aspect ratio and the megapixels of the final. Do this first: another size gives another picture.
3. Set the number next to Run to 4 and press Run.
4. Type the seed of your favourite into **seed** (it is in the file name) and set it to *fixed*.
5. Click the title **3 · FINAL**, press Ctrl+M, set the number next to Run to 1 and press Run.

The same seed at a bigger size gives a different picture. That is why the final takes your pick as a reference image and renders it again.

## Speed
One run per row, 2:3 portrait.

| | RTX 3060 12 GB | M5 Pro 48 GB |
|---|---|---|
| First preview, with the prompt rewriter | 84 s | 146 s |
| Next preview, same prompt | 17 s | 44 s |
| 4 MP final | about 3 min | about 5.5 min |
| 8 MP final | about 9 min | about 17 min |
| 16 MP final (experimental) | about 32 min (estimate) | about 70 min |
| Peak memory | 11.6 GB on the card, 19 GB RAM | 27 GB |

Previews are a quarter of the final size, so the preview times are for a 4 MP final. The 3060 time for 16 MP comes from a short run of 3 steps. 16 MP is experimental: my one full 16 MP render, on the Mac, had a visible seam and missing letters. I have not tested a PC with 16 GB of RAM or a Mac with less than 48 GB.

## The nodes
- **Reference Support**: makes ComfyUI's own *Set Reference Latent* node work with Ideogram 4.6. `prompt_strength` softens the text when a large final comes out too sharp.
- **Prompt Rewriter**: Ideogram's own two rewriting steps. It frees its memory before the picture starts.
- **Text Encoder Fix**: ComfyUI 0.47.0 hands over the last layer of the full Qwen3-VL file after its final norm, and Ideogram expects it before. Without the fix the details of the picture change.
- **VAE Fix (Mac)**: decodes large pictures without tiles, so there are no tone shifts between them.

On a Mac, the 4 MP final differs from Ideogram's own code by 0.3 out of 255 on average, with the same caption and noise (one picture compared).

## Good to know
- Small secondary text can come out as gibberish. Pick the preview with the cleanest text, because mistakes carry over into the final.
- The model likes to add signs and logos. "There is no other text anywhere in the picture" helps.
- Keep words like "crisp", "sharp" and "pores" out of the final's instruction. They get overdone at large sizes.

## Credits
Ideogram made the model and the prompt rewriter. ComfyUI's built-in Ideogram 4 support does most of the work here. The node code is MIT. The weights are under Ideogram's own licence.
