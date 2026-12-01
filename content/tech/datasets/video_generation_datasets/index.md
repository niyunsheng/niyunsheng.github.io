---
title: "Video Generation Datasets"
slug: "video-generation-datasets"
date: 2026-11-30T19:30:00+08:00
tags: ["UltraVideo", "DMAD-H3", "video dataset"]
categories: ["Datasets"]
summary: "UltraVideo's short clips, the 1920-wide copy, and the DMAD-H3-data latents made from that copy."
---

## UltraVideo

* [APRIL-AIGC/UltraVideo](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo)
* [xzc-zju.github.io/projects/UltraVideo](https://xzc-zju.github.io/projects/UltraVideo/)

![](https://xzc-zju.github.io/projects/UltraVideo/assets/images/ultravideo.png)
![](https://xzc-zju.github.io/projects/UltraVideo/assets/images/dataset_comparison.png)

The figure rounds the release to 42K and 17K. The release is 42,184 short and 16,597 long. Of the short set, 9,457 clips (22.4%) are 8K. `frame_width` is 3840 or 7680, `frame_height` is 1600–4320, and the short-set frame rate is 31,027 clips at 30 fps or below and 11,157 at 50 fps or above, down to 12 fps in the viewer.

Each row is one shot, with no detected cut inside it. The camera can still pan or walk. This row is `b8f2c890-3824-44f8-96b1-0419a858fa45.mp4`, cut from [A0dL_ZcQ5hg](https://www.youtube.com/watch?v=A0dL_ZcQ5hg&t=5s), *Rome 4K: Trevi Fountain, Temple of Hadrian & Hidden Gems*. The same upload has a second short row, `92ac6560-af99-42da-ac5d-d94444ff64ac.mp4`, frames 896–1023.

| Column | Value | Meaning |
| --- | --- | --- |
| `clip_id` | `b8f2c890-3824-44f8-96b1-0419a858fa45.mp4` | File name of this shot |
| `url` | `A0dL_ZcQ5hg` | YouTube id of the upload |
| `frame_width` | 3840 | Native width, pixels |
| `frame_height` | 2160 | Native height, pixels |
| `fps` | 30 | Frames per second |
| `start_frame` | 164 | First frame of this shot in the upload |
| `end_frame` | 313 | Frame index where the shot stops. `313 − 164 = 149`, so this index is not included |
| `total_frames` | 149 | Frame count of the shot |
| `start_time` | 5.466666667 | Start of the shot in the upload, seconds. `164 / 30` |
| `end_time` | 10.43333333 | End of the shot in the upload, seconds |
| `duration` | 4.966666667 | Length of the shot, seconds. `149 / 30` |
| `vtss_score` | 0.042560041 | Koala-36M Video Training Suitability Score |
| `motion_score` | 18.33989941 | Average RAFT optical-flow magnitude |
| `video_clip_score` | 0.261021495 | VideoCLIP-XL-v2 similarity between the shot and Summarized Description |

The other ten columns of this row are generated captions in `short.csv`. Qwen2.5-VL-72B writes the first nine from the video. Qwen3-4B writes Summarized Description from those nine strings and does not see the video. The prompts are in [UltraVideo issue 3](https://github.com/xzc-zju/UltraVideo/issues/3). Frame packing is left to the [Qwen2-VL video inference](https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct) notes.

### Where the clips come from

The source is about 5K YouTube videos, 4K or 8K, 1 minute to 2 hours, reviewed by hand. One search is Koala-36M above 4K, 25 fps, and 30 s, dropping weak view and like counts. The other is an LLM search over 108 topics in seven groups: scene, subject, action, time and event, camera motion, genre, and emotion. PySceneDetect's two-pass `AdaptiveDetector` cuts each upload into shots. DINOv2 on the first and last five frames drops dissolves the detector missed. A shot of 3–10 s is a short row. A shot of 10 s or more is a long row; under 60 s it also gives its middle 10 s to the short set, and over 60 s it gives 10 s from each side. That pass is 62K short and 25K long.


### `clips_short` and `clips_short_1920`

`frame_width` and `frame_height` in `short.csv` stay at the native size. A 16:9 3840×2160 frame is 1920×1080 in the 1920 copy, and a 7680×4320 frame is 1920×1080 there too.

| Folder | Pixels | Zips | Size |
| --- | --- | ---: | ---: |
| `clips_short` | native 4K/8K | 36 | 1386 GB |
| `clips_short_1920` | long side 1920, same 42,184 cuts | 8 | 292 GB |
| `clips_short_960` | long side 960 | 3 | 99 GB |
| Repo | the three copies above, plus `short.csv` and `long.csv` | | 1.78 TB |

```bash
hf download APRIL-AIGC/UltraVideo \
    --repo-type dataset \
    --include "clips_short_1920/*" \
    --include "short.csv" \
    --local-dir UltraVideo
```

`short.csv` is 227 MB. Long clips are a separate repo, [APRIL-AIGC/UltraVideo-Long](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo-Long).

### DMAD-H3-data

`real_latents` holds the 24,004 encoded clips. `prompt_cache` and `teacher_latents` follow the 124-frame tier.

| | |
| --- | --- |
| Hub | [ZhengmingYu/DMAD-H3-data](https://huggingface.co/datasets/ZhengmingYu/DMAD-H3-data) |
| Input | `short.csv`, `clips_short_1920` |
| Canvas | 768×1344, 24 fps |
| Captions | Detailed Description |
| Release | 303 GB, bfloat16, no decoded video |

| Result | Clips | Pixel frames | Latent frames |
| --- | ---: | ---: | ---: |
| Kept for training | 17,911 | 124 | 37 |
| Encoded, not in the training split | 6,093 | 107 | 32 |
| Shorter than 107 frames, marked `skip` | 18,179 | — | — |
| Removed in a manual review | 1 | — | — |

`00ee7351-5d2e-4e33-bf74-1fa1bc49fd6f` is a 124-frame training sample, cut from [HMSLPefUVeE](https://www.youtube.com/watch?v=HMSLPefUVeE&t=109s). The source shot is frames 3281–3487 at 29.97 fps, 6.87 s. The encode reads the 1920-wide file in `clips_short_1920_1.zip`. The probe is 6.89 s, above `124 / 24 + 0.05 = 5.22 s`, so the tier is 124 frames: 24 fps, cover-scale and center crop to 768×1344, and a centered window from `t0 = 0.862 s`. Detailed Description is caption index 11979, one of the 17,902 pool indices, so the text embedding and the teacher sample are both written.

| Step | Result |
| --- | --- |
| `real_latents` | `latents/6f/00ee7351-5d2e-4e33-bf74-1fa1bc49fd6f.pt`. `video_latent` `[24, 37, 48, 84]`, `audio_latent` `[2, 207, 32]`. Recorded in `manifest_rank0.jsonl` |
| `prompt_cache` | `conditions/79/condition_00011979.pt`. `prompt_embeds` `[1, 113, 5120]`, `text_token_tags` `[113]` |
| `teacher_latents` | `79/00011979.pt`. `video_rows` `[1, 37296, 96]`, `audio_rows` `[1, 414, 32]` |
