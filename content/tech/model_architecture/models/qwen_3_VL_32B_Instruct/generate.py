"""Build Qwen3-VL-32B-Instruct with the local class and the checkpoint directory.

qwen_3_VL_32b_instruct/modeling_qwen3_vl.py supplies Qwen3VLForConditionalGeneration.
qwen_3_VL_32b_instruct/processing_qwen3_vl.py supplies Qwen3VLProcessor.
qwen_3_VL_32b_instruct/image_processing_qwen2_vl.py supplies Qwen2VLImageProcessorFast.
from_pretrained reads config.json, generation_config.json, and the safetensor shards
from hf_ckpts/Qwen/Qwen3-VL-32B-Instruct.

required: python -m pip install transformers==5.22.1

  python generate.py
"""

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "qwen_3_VL_32b_instruct"
WEIGHTS = Path("/lustre/fsw/portfolios/coreai/users/yunshengn/hf_ckpts/Qwen/Qwen3-VL-32B-Instruct")
IMAGE = ROOT / "demo.jpg"

sys.path.insert(0, str(CODE_DIR))
import transformers.models.qwen2_vl.image_processing_qwen2_vl as upstream_qwen2_vl_image
from image_processing_qwen2_vl import Qwen2VLImageProcessorFast
from modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from processing_qwen3_vl import Qwen3VLProcessor

# preprocessor_config.json still says Qwen2VLImageProcessorFast. transformers 5.22.1
# strips the Fast suffix and imports Qwen2VLImageProcessor from the module above.
upstream_qwen2_vl_image.Qwen2VLImageProcessor = Qwen2VLImageProcessorFast


def attn_implementation() -> str:
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return "sdpa"
    return "flash_attention_2"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-VL-32B needs a CUDA GPU.")

    implementation = attn_implementation()
    print(f"loading {WEIGHTS}  attn={implementation}", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        WEIGHTS,
        dtype=torch.bfloat16,
        attn_implementation=implementation,
        device_map="cuda",
        local_files_only=True,
    )
    print(
        f"{model.config.model_type}  layers={model.config.text_config.num_hidden_layers}  "
        f"hidden={model.config.text_config.hidden_size}  device={model.device}  "
        f"module={model.__class__.__module__}",
        flush=True,
    )

    processor = Qwen3VLProcessor.from_pretrained(CODE_DIR, local_files_only=True)
    print(f"processor={processor.__class__.__module__}.{processor.__class__.__name__}", flush=True)

    # The processor reads chat_template.jinja; this snapshot keeps the template on the tokenizer.
    if processor.chat_template is None:
        processor.chat_template = processor.tokenizer.chat_template
    messages = [
        {"role": "system", "content": "You are a helpful and harmless assistant."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "This image."},
                {"type": "image", "image": str(IMAGE)},
                {"type": "text", "text": "Question: How many cats in this image?"},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    print(processor.tokenizer.decode(inputs["input_ids"][0]))
    print(inputs["pixel_values"].shape, inputs["pixel_values"].dtype, inputs["image_grid_thw"])
    print(inputs["mm_token_type_ids"][0])

    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)
    print(
        f"input_ids={tuple(inputs['input_ids'].shape)}  pixel_values={tuple(inputs['pixel_values'].shape)}",
        flush=True,
    )
    generated = model.generate(**inputs, max_new_tokens=256)
    trimmed = [out[len(src) :] for src, out in zip(inputs["input_ids"], generated)]
    print(processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])


if __name__ == "__main__":
    main()
