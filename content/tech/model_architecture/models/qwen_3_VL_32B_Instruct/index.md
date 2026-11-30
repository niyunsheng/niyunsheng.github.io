---
title: "Qwen3-VL: Template, Vision Tower, and a Causal Backbone"
slug: "qwen3-vl"
date: 2026-11-27T21:30:00+08:00
tags: ["Qwen3-VL", "ViT", "M-RoPE"]
categories: ["Open Model Architectures"]
series: ["vision language model"]
summary: "Each image contributes N <|image_pad|> tokens. The ViT attends fully inside the image, the merger projects 2×2 patches to the language-model width, and those vectors replace the pad embeddings. The language model stays causally masked."
---

<p align="center">
    <img src="https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3-VL/qwen3vl_arc.jpg" width="80%"/>
</p>

Numbers below are for Qwen3-VL-32B-Instruct with `transformers==5.22.1`. The weights split into three pieces and sum to **33.357B**:

| | embedding + `lm_head` | vision tower | LLM trunk |
| --- | --- | --- | --- |
| parameters | 1.556B | 0.595B | 31.206B |

The token embedding and `lm_head` are not tied. Each is 0.778B. The LLM trunk is the 64 decoder layers plus the final RMSNorm, without either vocabulary matrix.

| | vision tower | LLM trunk |
| --- | --- | --- |
| layers | 27 | 64 |
| width | 1152 | 5120 |
| heads | 16 heads, dim 72, QKV the same width | 64 query heads, 8 KV heads, dim 128 |
| MLP | 4304, with bias | 25600, SwiGLU, no bias |
| other | `Conv3d` kernel `2×16×16`; learned positions `48×48×1152`; 1 merger plus 3 deepstack mergers, projecting to 5120 | vocab size 151936 |

## Chat template

`messages` supply roles and content. The Jinja template in `tokenizer_config.json` adds the special tokens. The template does not contain a default “You are a helpful assistant.” A system prompt is whatever you put in a `role: system` message. With `add_generation_prompt=True`, the string ends in `<|im_start|>assistant\n`. The filename never enters the prompt.

One image becomes N `<|image_pad|>` tokens in the model input, and N is the number of image tokens for that image. The Jinja source writes a single pad:

```text
<|vision_start|><|image_pad|><|vision_end|>
```

`Qwen3VLProcessor.replace_image_token` repeats that one token N times before tokenization. `merge_size = 2` and a still image has `T = 1`, so

```text
N = grid_h × grid_w / 4
```

`480×640` is already a multiple of 32, so the grid is `1×30×40` and `N = 300`. Two copies of that image, with text between them, expand to:

```text
<|im_start|>system
You are a helpful and harmless assistant.<|im_end|>
<|im_start|>user
This image.<|vision_start|><|image_pad|>×300<|vision_end|>Question: How many cats in this image?<|vision_start|><|image_pad|>×300<|vision_end|><|im_end|>
<|im_start|>assistant
```

`<|vision_start|>` and `<|vision_end|>` stay ordinary text tokens. Only `<|image_pad|>` (id `151655`) is overwritten by vision features.

## From pixels to the pad embedding

There is no crop. `smart_resize` rounds height and width to multiples of 32 and keeps the pixel count inside `[65536, 16777216]`, then resizes the whole image with bicubic interpolation. Pixels are divided by 255 and then shifted by `(x - 0.5) / 0.5`.

`patch_size = 16` and the temporal kernel length is 2. A still image fills that axis by repeating the same frame. Each patch is `3×2×16×16 = 1536` values, stored in `2×2` blocks so the merger can concatenate every four vectors. `480×640` produces `pixel_values` of shape `(1200, 1536)`.

Those 1200 patches enter the vision tower:

1. `Conv3d` maps each patch to 1152.
2. A learned `48×48` absolute position is added. Any other grid is sampled from that table with bilinear interpolation.
3. 27 transformer blocks. Attention inside one image is full, and each block rotates Q and K with 2D RoPE.
4. The merger concatenates every four neighboring patches, `4608 → 5120`. The result, `(300, 5120)`, is `pooler_output`.

The language model first embeds the whole prompt from the vocabulary. It then `masked_scatter`s the 300 vectors onto positions where `input_ids == 151655`. `last_hidden_state` is the pre-merger tensor `(1200, 1152)` and is not written into the prompt. Layers 8, 16, and 24 each emit another `(300, 5120)` tensor. Those three are added onto the image-token hidden states of the first three language-model layers. They do not take part in the scatter.

## Full attention in the tower, causal attention in the trunk

Vision attention has `is_causal = False`. The 1200 patches of one image all see each other. Several images are packed into one sequence and split by `cu_seqlens`, so one image does not attend to another.

The language model has `is_causal = True`. Image tokens are ordinary positions in that causal order: later text sees every image token, and an early image token does not see later text. With no padding, `create_causal_mask` returns `None` and FlashAttention uses its own `is_causal`. Who can see whom does not depend on the 3D coordinates below.

## Position encodings

The vision tower has two position signals. The language model has a third.

The `48×48` absolute table is `nn.Embedding(2304, 1152)`, with `2304 = 48×48`, and it is learned. It is added to every patch before the blocks, so both attention and the MLP carry it. The interpolation indices and weights have no parameters. With `align_corners=True`, row 0 and row `H-1` of an `H×W` grid land on table rows 0 and 47, and the same mapping fills the width. On a `30×40` grid, which is smaller than 48, neighboring patches sit farther apart on the table. A larger grid still uses the same table, so neighbors sit closer together. Different sizes produce different indices and weights.

Vision RoPE runs inside every attention block and rotates only Q and K. The frequencies are not trained. The base is `10000`. The head dimension is `1152 / 16 = 72`: 36 frequencies, 18 for height and 18 for width, then duplicated to 72. The coordinates are the patch’s own `(row, col)`. Adjacent patches differ by 1, and this RoPE does not read the `48×48` table.

The language model uses 3D M-RoPE with base `5000000`. The head dimension is 128. Its 64 frequencies are split by `mrope_section = [24, 20, 20]` across time, height, and width, so the time axis gets four extra frequencies, and the 64 are duplicated to 128. `position_ids` has shape `(4, batch, seq)`. Row 0 is `0, 1, 2, ...` and is used only by the causal mask. Rows 1–3 are time, height, and width. A text token has the same value on all three rows. A `30×40` image is first reduced to `15×20`. Its 300 image tokens share that grid, and the position counter advances by `max(30, 40) / 2 = 20`.
