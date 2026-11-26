# MiniMax H3 + Open-H3-Regenerate-2K — Kaggle GPU T4×2 Edition (Kashif's fork)

A Kaggle notebook that runs **MiniMax H3** (text/image → video + synced stereo audio) together with
**NVIDIA Open-H3-Regenerate-2K** (384p preview → 720p / 1080p / 2K upscale), on free Kaggle **2× T4 GPUs**,
behind a Gradio web UI.

This repository is a modified fork of the original `minimax-h3-open-h3-regenerate-2k` notebook. See
**[What's changed in this fork](#whats-changed-in-this-fork)** below for exactly what was added/edited.

---

## Features

- **🎬 Preview** — a 384p video with audio in ~2 minutes (Text → Video, Image → Video, or First+Last-Frame → Video).
- **🔍 Upscale** — regenerate any preview at 720p, 1080p or 2K, keeping motion, composition and audio.
- **🎞️ Upscale your own video** — upload a low-res clip and upscale it the same way.
- **🎨 LoRAs** — 9 built-in style/motion LoRAs, plus custom `.safetensors` URL or upload.
- **⚡ Tensor-parallel DiT** across both T4 GPUs, INT8 tensor-core kernels, two-GPU VAE decode.
- **📦 Batch Scene Generator (new in this fork — see below)** — generate up to 20 scenes from
  images/prompts and get them auto-joined into one MP4.
- **🔗 Join Videos (new in this fork — see below)** — join 2–4 already-downloaded videos into one MP4,
  no GPU needed.

## Requirements

- Kaggle notebook with **Accelerator: GPU T4 × 2** and **Internet: on** (Settings sidebar).
- No local setup needed — Step 1 downloads/installs everything (~55 GB on first run, ~6–12 min).

## Quick start

1. Open the notebook on Kaggle, enable GPU T4×2 + Internet.
2. Run **Step 1** (environment + model downloads).
3. Run **Step 2** (loads the models, ~4 min, then starts the UI). Open the printed **Cloudflare** or
   **Gradio share** link.
4. Single-scene use: write a prompt, pick an output resolution, press **🎬 Generate**.
5. Batch use: scroll to **📦 Module 1 — Batch Scene Generator** at the bottom of the page (see below).

> 💾 **Tip:** after the first run, save `/kaggle/tmp/h3_models`, `/kaggle/tmp/h3_loras` and
> `/kaggle/tmp/h3_regen` as a Kaggle Dataset and attach it with **Add Input** — Step 1 will find the
> files there and skip re-downloading.

---

## What's changed in this fork

This fork makes two kinds of changes on top of the original notebook. **Nothing in the original model
code, tensor-parallel setup, or single-scene generate/upscale/upload logic was modified or removed** —
every addition below reuses those functions as-is.

### 1. Added: Module 1 — Batch Scene Generator

A new section at the bottom of the Step 2 UI that lets you queue up to **20 scenes** (image + prompt +
duration each) and get one finished, joined video back, instead of generating and joining clips by hand.

**New functions added inside Step 2's engine script** (all new — none of these existed before):

| Function | Purpose |
|---|---|
| `prepare_batch()` | Builds a manifest from the 20 scene rows; saves each scene's image to disk. |
| `resume_batch()` | Reloads an existing manifest (e.g. after a disconnect) for another run. |
| `_batch_job()` | Runs the scenes one at a time through the **existing, unmodified** `make_preview()`; skips scenes already marked done. |
| `join_scene_videos()` | FFmpeg-concatenates the finished scene clips into one MP4 (stream-copy, with a re-encode fallback). |
| `start_batch_generation()` | Gradio click handler that kicks off a batch job. |
| `poll_batch()` | Polls batch progress/result for the UI every few seconds. |
| `load_last_batch()` | Finds and reloads the most recent incomplete batch on disk. |

**New UI elements added:** 20 scene rows (image / prompt / duration), a **📦 Generate batch** button, a
**🔄 Load last incomplete batch** button, a batch status box, and a final joined-video player.

**How it behaves:**
- Scenes are generated **one at a time**, reusing the exact same preview pipeline as the single-scene
  **🎬 Generate** button — no separate/duplicate model code.
- Every scene's result is saved to `outputs/batches/<batch_id>/manifest.json` as it finishes, so progress
  survives a Kaggle disconnect.
- If a scene fails, the rest continue; fixing the prompt/image and pressing **Generate batch** again
  retries **only** the failed/missing scenes — already-done scenes are kept.
- Once every scene succeeds, they're automatically joined into `final_joined.mp4` with FFmpeg.
- Runs under the **same single-job mutex** (`JOB["running"]`) as the single-scene stages, so a batch and
  a single-scene generation/upscale can never run at the same time and compete for the GPUs.

**Known limitation:** this module only covers *generation*. Long-video **upscaling in resumable
segments** (Module 2) is not part of this fork yet — planned as a follow-up.

### 2. Added: Module 3 — Join Videos

A second new section, below Module 1, that joins **2 to 4 already-downloaded video files** (e.g. the
`final_joined.mp4` outputs of two different Module 1 batches) into one final MP4 — no GPU, no model
involved, pure FFmpeg. Fully independent of Module 1: it can run on any day, with any previously
downloaded videos, and even while a generation/upscale/batch job is using the GPUs.

**New functions added inside Step 2's engine script:**

| Function | Purpose |
|---|---|
| `_probe_video()` | Reads a video's resolution, fps, codec and pixel format via `ffprobe`. |
| `join_uploaded_videos()` | Checks whether all inputs already match; normalizes (scale/pad/fps) any that don't, then joins. |
| `start_join_module3()` | Gradio click handler — validates the chosen order, then calls the above. |

**New UI elements added:** 4 video upload slots ("Part 1"–"Part 4"), a **Position** dropdown per slot
(so uploads don't need to be in final order), a **🔗 Join videos** button, a status box, and the
joined-video player.

**How it behaves:**
- Reuses `join_scene_videos()` (the FFmpeg concat helper written for Module 1) as its actual join step —
  no duplicate FFmpeg logic.
- `ffprobe`s every input first; if they already share the same resolution, fps, codec (h264) and pixel
  format (yuv420p), it does a fast stream-copy concat.
- If they don't match, each clip is first normalized — scaled and padded (letterboxed, aspect ratio
  preserved) to the **largest** resolution found among the inputs, and re-timed to the **highest** fps
  found — before the same stream-copy concat, so mismatched source files never break the join.
- Needs exactly 2–4 non-empty slots with distinct Position values, or it reports what's wrong instead of
  guessing.

**Known limitation:** this module joins whatever video files you give it; it does not itself decide which
files belong together — that's on the user, as intended (so today's 2-clip join and tomorrow's 4-clip
join both just work, per the original spec).

### 3. Changed: re-branding

All references to the original "AIQuest Academy" branding were renamed to **Kashif**, and the associated
YouTube / X / website links were removed (no replacement links were supplied). This touched:

- The title banner and footer (markdown cells).
- The Gradio UI's header, subtitle, footer, and browser tab title.
- Console `print()` messages in Step 1 and Step 2.
- A code comment labeling the UI-building section.

No functional code was touched by this change — only display text/links.

---

## Repository structure

```
.
├── minimax-h3-open-h3-regenerate-2k.module1.ipynb   # the notebook (Step 1 + Step 2 + Module 1)
└── README.md                                         # this file
```

## Notes / caveats

- Module 1 and Module 3 have been reviewed and syntax-checked but **not yet run end-to-end on a live
  Kaggle GPU session** — test Module 1 with 1–2 short scenes before committing to a full 20-scene batch,
  and test Module 3 with 2 short clips before joining longer ones.
- Resume/retry works within the same running engine session (and across a disconnect, via the on-disk
  manifest); it does not persist LoRA/file-upload objects across a full kernel restart — those need to be
  re-selected before pressing **Generate batch** again after a restart.

## Credits

- **MiniMax H3** and **Open-H3-Regenerate-2K** — NVIDIA / original model authors.
- **Wan2GP** pipeline integration — original notebook author(s).
- Fork, Module 1 (Batch Scene Generator), and re-branding — **Kashif**.
