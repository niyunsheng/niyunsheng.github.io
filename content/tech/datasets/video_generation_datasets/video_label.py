"""Label one clip the way UltraVideo builds its ten caption columns.

The two prompts are the ones posted in
https://github.com/xzc-zju/UltraVideo/issues/3
The paper (arXiv:2506.13691) names the models: Qwen2.5-VL-72B writes the
nine strings, Qwen3-4B writes Summarized Description. The issue points at
the Qwen2-VL video-inference section for how the frames are packed, and
does not publish fps, pixel budget, or the generation length. ``--fps``
and ``--max-pixels`` therefore default to the numbers in the Qwen2.5-VL
model card's video example, not to a setting UltraVideo reported.

Requires ``transformers``, ``qwen-vl-utils[decord]==0.0.8``, and the two
checkpoints. Qwen2.5-VL-72B needs several GPUs under ``device_map="auto"``.
"""

import argparse
import ast
import json
import re
from pathlib import Path

CAPTION_KEYS = [
    "Brief Description",
    "Detailed Description",
    "Background",
    "Theme Description",
    "Style",
    "Shot Type",
    "Camera Movement",
    "Lighting",
    "Video Atmosphere",
]
ATTRIBUTE_KEYS = ("Video Attributes Analysis", "Video Attribute Analysis")

# Model-card video example. Not a published UltraVideo hyperparameter.
EXAMPLE_FPS = 1.0
EXAMPLE_MAX_PIXELS = 360 * 420

STAGE1_PROMPT = (
    "Analyze the video strictly from multiple dimensions to avoid content repetition, output with a dictionary format, The value of 'Video Attribute Analysis' is a dictionary, while the values of the rest are all strings. 1. Brief Description: Summarize the main content of the scene. 2. Detailed Description: Elaborate on the thematic content and scene description of the video, including information related to scene transitions, changes in shot sizes, and camera movements in relation to the visual content, no less than 500 words. 3. Background: Describe the environment where the theme is set. 4. Theme Description: Describe each theme in the picture (it can be a single cat or a single person, or a group of people). For example, describe the appearance features (shape/color), material (matte/mirror surface/texture/matte soft light/transparent refraction), movement trajectory, interactive actions, emotions (facial expressions/body language), spatial relationships, physical effects (smoke diffusion/liquid splashing), and the time dimension (showing the blooming of an epiphyllum through time-lapse photography). 5. Style: Describe the style of the video, such as documentary style, film style, science fiction style, CG, animation, 3D, etc. 6. Shot Type: Identify the types of shots in the video, such as aerial shots, close-up shots, medium close-up shots, medium shots, long shots, and extreme long shots. 7. Camera Movement: Identify the types of camera movements, such as dolly in (straight forward movement/zoom in), dolly out (straight backward movement/zoom out), tracking shot (horizontal panning/vertical lifting/curved trajectory), follow shot (moving in the same direction as the subject, front follow/back follow/side follow), crane shot (vertical upward/downward/diagonal lifting and lowering), circling shot (circular movement around the subject), combined shot (push + pan/tracking + crane/follow + circle), and subjective shot (simulating the viewpoint of a character, often accompanied by handheld shaking). 8. Lighting: Describe the lighting of the video. For example, under the types of time and natural light effects, there are early morning/sunrise (soft warm orange light, low contrast), evening/sunset (long shadows, amber gradient, Tyndall effect), noon (strong direct light, strong contrast between light and dark), blue hour (cold dim light, a sense of tranquility), and moonlight night scene (low illumination silver-gray tone, contour light). Under the types of light source and direction, there are artificial lighting setups, such as key light + fill light + backlight, dramatic highlights, three-dimensional hierarchical lighting, soft light, hard light, front light, backlight, and backside light. 9. Video Atmosphere: For example, comfortable and healing (warm, peaceful, lazy, a homely feeling), dynamic and tense (motion blur, high contrast, cool tones, rapid camera movements), mysterious and suspenseful (low illumination, high proportion of shadows, single-color light). 10. Video Attributes Analysis: list and output the results of the video's picture attributes with 'Yes' or 'No' (for example, [Subtitles: No, Watermark: No, Professional and Highly Aesthetic Video: Yes]), strictly including the following attributes orderly: Subtitles, Abnormal Color Patches, Green Screen, Blue Screen, Transition Effects, Watermarks, Stickers, Borders, Split Screens, Screen Recordings, Picture-in-Picture, Still Video, Blurred Video, Scrambled Video, Black-and-White Video, Solid-Color Backgrounds, and Professional and Highly Aesthetic Video."
)


def summary_prompt(fields):
    """Second-stage prompt, same construction as the issue."""
    cap_info = ""
    for key in CAPTION_KEYS:
        cap_info += f'"{key}": "{fields[key]}" '
    return (
        "The captions of a video in multiple dimensions are as follows. "
        "Summarize them into a complete single caption without any redundant or "
        "irrelevant output content, being strictly faithful to the original "
        f"descriptions and without any omissions: {cap_info}"
    )


def parse_caption_dict(text):
    """Pull the dictionary the first prompt asked for out of the model text."""
    body = text.strip()
    fence = re.search(r"```(?:python|json)?\s*(.*)```", body, flags=re.DOTALL)
    if fence:
        body = fence.group(1).strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"model output has no dictionary:\n{text}")
    blob = body[start : end + 1]
    try:
        parsed = ast.literal_eval(blob)
    except (SyntaxError, ValueError):
        parsed = json.loads(blob)
    if not isinstance(parsed, dict):
        raise ValueError(f"parsed value is {type(parsed).__name__}, not a dict")
    return parsed


def _take(parsed, *names):
    for name in names:
        if name in parsed:
            return parsed[name]
    raise KeyError(f"none of {names} in {sorted(parsed)}")


def nine_fields(parsed):
    fields = {}
    for key in CAPTION_KEYS:
        value = _take(parsed, key)
        fields[key] = value if isinstance(value, str) else str(value)
    return fields


def _generate(model, input_ids, max_new_tokens):
    import torch

    with torch.inference_mode():
        generated = model.generate(
            **input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    prompt_len = input_ids["input_ids"].shape[1]
    return generated[:, prompt_len:]


def caption_video(video_path, vl_model, fps, max_pixels, max_new_tokens):
    """Qwen2.5-VL-72B: one prompt, nine strings plus the attribute dict."""
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vl_model, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(vl_model)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": Path(video_path).expanduser().resolve().as_uri(),
                    "max_pixels": max_pixels,
                    "fps": fps,
                },
                {"type": "text", "text": STAGE1_PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages, return_video_kwargs=True
    )
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )
    inputs = inputs.to(model.device)
    trimmed = _generate(model, inputs, max_new_tokens)
    output = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    del model, processor, inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    parsed = parse_caption_dict(output)
    return nine_fields(parsed), _take(parsed, *ATTRIBUTE_KEYS), output


def summarize(fields, text_model, max_new_tokens):
    """Qwen3-4B reads the nine strings and writes Summarized Description."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(text_model)
    model = AutoModelForCausalLM.from_pretrained(
        text_model, torch_dtype="auto", device_map="auto"
    )
    messages = [{"role": "user", "content": summary_prompt(fields)}]
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    trimmed = _generate(model, inputs, max_new_tokens)
    caption = tokenizer.decode(trimmed[0], skip_special_tokens=True).strip()
    caption = re.sub(r"<think>.*?</think>", "", caption, flags=re.DOTALL).strip()
    return caption


def label_video(video_path, vl_model, text_model, fps, max_pixels, max_new_tokens):
    fields, attributes, raw = caption_video(
        video_path, vl_model, fps, max_pixels, max_new_tokens
    )
    fields["Summarized Description"] = summarize(fields, text_model, max_new_tokens)
    fields["Video Attributes Analysis"] = attributes
    fields["raw_stage1"] = raw
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="one shot, an mp4")
    parser.add_argument("--vl-model", default="Qwen/Qwen2.5-VL-72B-Instruct")
    parser.add_argument("--text-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--fps", type=float, default=EXAMPLE_FPS)
    parser.add_argument("--max-pixels", type=int, default=EXAMPLE_MAX_PIXELS)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Detailed Description is asked for 500 words, so the demo's 128 is too small",
    )
    args = parser.parse_args()
    labeled = label_video(
        args.video,
        args.vl_model,
        args.text_model,
        args.fps,
        args.max_pixels,
        args.max_new_tokens,
    )
    print(json.dumps(labeled, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
