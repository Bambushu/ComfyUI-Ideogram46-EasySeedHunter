# Ideogram 4.6 Easy Seed Hunter for ComfyUI

Hunt small, finish big. Make 4 quick previews, pick one, and render that same picture at up to 8 MP. There is one workflow for NVIDIA and one for Apple Silicon. The NVIDIA version runs on a 12 GB RTX 3060.

This repo has the two workflows and the small nodes they need. It is a community project, not an official Ideogram release.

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

## Edit a picture, or use references
The **4 · EDIT** group on the right is off by default. It runs Ideogram 4.6 as the editor it was built as.
1. Click **2 · HUNT** and press Ctrl+M (off). Click **4 · EDIT** and press Ctrl+M (on).
2. Load your picture in **image 1** and write the change in **Edit instruction**: "Edit image 1. Remove the two people on the road. Keep everything else exactly as it is."
3. For more references, click **image 2** or **image 3**, press Ctrl+M, and name them in the text: "the controller from image 2".
4. To make a new picture from references (a character, a product), set **result size** to *Size box*. The aspect ratio and megapixels then come from box 1.

**keep unchanged pixels** does what Ideogram's own code does after an edit: everything the edit did not touch is copied back from image 1, so it stays exactly the same. On the test plate below, 2.8% of the picture changed, all of it where the people were.

Tested on the Mac, seed 42, one run each:

| Test | Result | Time (M5 Pro) |
|---|---|---|
| Remove two people and a dust cloud from a road plate (1920x1088) | clean fill, rest of the frame untouched | 3.5 min |
| A girl plus two photos of a controller: "she holds it like a gamer" | right hold, face and clothes kept | 8.5 min (references at 4 MP) |
| A robot from a character sheet (front, side, back in one picture) in a new scene | design kept, but it copied the sheet's side-view pose | 3.8 min (sheet at 4 MP) |
| The same robot from the three views as three separate images | design kept and the pose that was asked for | 5.5 min |

On NVIDIA (RTX 3060 12 GB, references at 2 MP): the plate edit took 73 s and came out the same as on the Mac; the girl with the controller took 106 s, with the same hold. Peak 10.9 GB on the card, 19 GB RAM.

So for a character, load the views as separate images rather than one sheet. References are used at up to 2 MP each: 4 MP kept the same robot design and took 60% longer. Edits get rough above about 4 MP; the edit group defaults to 2 MP.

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
- **Edit Images**: up to three pictures as references for an edit, each sized the way Ideogram's own code does it (sides a multiple of 32, about 20 MP of references in total). It gives the result the shape of image 1.
- **Keep Unchanged Pixels**: Ideogram's snapback, rewritten without OpenCV. It copies back everything an edit did not change.

ComfyUI's own code after 0.47.0 handles the offset, the latent statistics and references itself. The loaders and Reference Support see that and step aside, so the workflow runs on both (tested on a Mac against ComfyUI master of 9 December 2026).

On a Mac, with the same caption and noise, the 4 MP final differs from a render by Ideogram's own code by 6.5 out of 255 on average: the same picture, with the small differences int8 rounding brings (one picture compared).

## Good to know
- Small secondary text can come out as gibberish. Pick the preview with the cleanest text, because mistakes carry over into the final.
- The model likes to add signs and logos. "There is no other text anywhere in the picture" helps.
- Keep words like "crisp", "sharp" and "pores" out of the final's instruction. They get overdone at large sizes.

## Credits
Ideogram made the model and the prompt rewriter. ComfyUI's built-in Ideogram 4 support does most of the work here. The node code is MIT. The weights are under Ideogram's own licence.
