"""One MiniMax-H3 t2va training sample from DMAD-H3-data.

The index is the 124-frame tier, the split `train/h3` actually trains on.
Each item is the bundle `RealLatentPool.draw` loads for one clip:

- `video_latent`       [24, 37, 48, 84]   real clip, MiniMax-H3 video VAE
- `audio_latent`       [2, 207, 32]       real clip, MiniMax-H3 audio VAE
- `prompt_embeds`      [1, L, 5120]       Qwen3-VL layer 50 of Detailed Description
- `text_token_tags`    [L]                all 1s (text, no keyframe)
- `teacher_video_rows` [1, 37296, 96]     one 31-step H3 sample, packed
- `teacher_audio_rows` [1, 414, 32]

`L` changes with the caption, so a DataLoader should use batch size 1.
Tensors stay bfloat16, as stored. The DMAD trainer casts them to float32.
"""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

DEFAULT_ROOT = Path("/lustre/fsw/portfolios/coreai/users/yunshengn/hf_ckpts/ZhengmingYu/DMAD-H3-data")


def data_file(root, name):
    """Flat path, or the two-character shard folder used in the release."""
    root = Path(root)
    flat = root / name
    if flat.is_file():
        return flat
    return root / Path(name).stem[-2:] / name


class DMADH3Dataset(Dataset):
    def __init__(self, root=DEFAULT_ROOT, num_frames=124):
        root = Path(root)
        self.root = root
        self.num_frames = num_frames
        self.cond_dir = root / "prompt_cache" / "conditions"
        self.latent_dir = root / "real_latents" / "latents"
        self.teacher_dir = root / "teacher_latents"

        clip_to_index = {}
        map_path = root / "ultravideo_prompts" / "ultravideo_index_to_clipid.jsonl"
        with map_path.open() as handle:
            for line in handle:
                row = json.loads(line)
                for clip_id in row["clip_ids"]:
                    clip_to_index.setdefault(clip_id.rsplit(".", 1)[0], int(row["index"]))

        self.samples = []
        for manifest in sorted((root / "real_latents").glob("manifest_rank*.jsonl")):
            with manifest.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    if "skip" in row or row.get("num_frames") != num_frames:
                        continue
                    clip_id = row["clip_id"]
                    index = clip_to_index.get(clip_id)
                    if index is None:
                        continue
                    self.samples.append((clip_id, index))
        if not self.samples:
            raise RuntimeError(f"no {num_frames}-frame clips under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        clip_id, index = self.samples[i]
        real = torch.load(data_file(self.latent_dir, f"{clip_id}.pt"), map_location="cpu", weights_only=False)
        condition = torch.load(
            data_file(self.cond_dir, f"condition_{index:08d}.pt"),
            map_location="cpu",
            weights_only=False,
        )["conditioning"]["positive"]
        teacher = torch.load(
            data_file(self.teacher_dir, f"{index:08d}.pt"),
            map_location="cpu",
            weights_only=False,
        )
        return {
            "clip_id": clip_id,
            "caption_index": index,
            "video_latent": real["video_latent"],
            "audio_latent": real["audio_latent"],
            "prompt_embeds": condition["prompt_embeds"],
            "text_token_tags": condition["text_token_tags"],
            "teacher_video_rows": teacher["video_rows"],
            "teacher_audio_rows": teacher["audio_rows"],
        }


if __name__ == "__main__":
    dataset = DMADH3Dataset()
    print(f"{len(dataset)} clips at {dataset.num_frames} frames")
    item = dataset[0]
    print("clip_id", item["clip_id"], "caption_index", item["caption_index"])
    for key, value in item.items():
        if torch.is_tensor(value):
            print(f"{key:<22} {tuple(value.shape)} {value.dtype}")
