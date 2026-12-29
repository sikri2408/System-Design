# GenAI system design: Chapter 11, Text-to-Video Generation

28 Dec 2026 · @Gandharv Sikri

## 1. Problem and requirements

**Text-to-video turns a written scene description into a short video.** Think of Chapter 9 (text-to-image) plus time: many frames that must move smoothly.

Example prompt: “A dog playing fetch in a park on a sunny day.” The system must show the dog moving, the park, and the sunny mood.

| Requirement | Decision |
| --- | --- |
| Video length | 5 seconds |
| Resolution | 720p (1280x720) |
| Frame rate | 24 FPS, so 120 frames |
| Latency | A few minutes is fine at first |
| Content | Any genre or subject |
| Language | English only |
| Audio | None, silent videos |
| Training data | About 100 million videos with captions (some noisy or non-English) |
| Starting point | A pretrained text-to-image model exists |
| Compute | Over 6,000 H100 GPUs |
| Safety | Must block harmful videos |

## 2. Frame it as an ML task

**Input:** a text prompt. **Output:** a 5-second 720p video that matches the text in looks and in motion.

Diffusion models work well for video, just as for images. The new problem is cost: 120 frames of 1280x720 pixels is a huge amount of data.

### Latent diffusion model (LDM)

**Crisp point: an LDM denoises a small compressed version of the video, not the full pixels.**

- A separate **compression network** (a VAE, a model that squeezes data) has a visual encoder and a visual decoder.
- The encoder turns video into a small **latent** (compact numeric summary). The decoder turns a latent back into video.
- The diffusion model is trained only in latent space, so it needs far less compute.

Example: shrinking both space and time by 8x turns 120 frames of 1280x720 into 15 frames of 160x90 latents.

To generate: start from random latent noise, denoise it step by step while following the text, then decode it into pixels.

![Diagram: Latent diffusion denoises a small latent, then decodes it to video (latent diffusion model)](images/chart-17e02ba9b5b5ab3c.png)

+ Training setup: compress once
  + Original video · 120 frames, 720p
  + Visual encoder · 8x smaller in space, time
  + Latent video · 15 frames, 160x90
  + Train diffusion · on latents only
+ Generation: denoise, then decode
  + Random noise · in latent space
  + Diffusion model · many denoise steps
  + Denoised latent · clean but small
  + Visual decoder · back to pixels
+ The text prompt is encoded and guides every denoising step.
+ Original video → Visual encoder
+ Visual encoder → Latent video
+ Latent video → Train diffusion
+ Random noise → Diffusion model
+ Diffusion model → Denoised latent
+ Denoised latent → Visual decoder
+ Denoised latent → Latent video

The expensive denoising loop runs on the small latent; only the last step touches full pixels.

## 3. Data preparation

### Videos: three steps

1. **Filter bad videos.** Drop low-resolution, very short, slow-motion or distorted ones; remove duplicates so no video is over-represented; remove harmful content with detection models.
2. **Standardize.** Cut long videos into 5-second clips, re-encode to 24 FPS, resize and crop to 1280x720.
3. **Precompute latents.** Run every video through the compression encoder once and store the result. Training then reads latents directly instead of re-compressing millions of videos every run.

### Captions

- **Missing or non-English captions:** generate new ones with a video captioning model such as LLaMA3-Video or LLaVA.
- **Re-captioning:** rewrite existing captions to be longer and more detailed. Richer captions improve quality and text match.
- **Precompute caption embeddings** with the text encoder and store them too.

The result is pairs of video latents and caption embeddings, ready for training.

![Diagram: Videos and captions are prepared once, then stored (data preparation)](images/chart-55706c1937044e2a.png)

+ Video track
  + Raw videos · 100 million (Raw input)
  + Filter · quality, dupes, harm (Video cleanup)
  + Standardize · 5s, 24 FPS, 720p (Video cleanup)
  + Precompute latents · stored video latents (Stored for training)
+ Caption track
  + Raw captions · noisy or missing (Raw input)
  + Re-caption · fill gaps, add detail (Caption work)
  + Text encoder · pretrained (Caption work)
  + Caption embeddings · stored (Stored for training)
+ Raw videos → Filter
+ Filter → Standardize
+ Standardize → Precompute latents
+ Raw captions → Re-caption
+ Re-caption → Text encoder
+ Text encoder → Caption embeddings

Both tracks end in stored files, so training never repeats this work.

## 4. Model development

Two architectures can work: **U-Net** and **DiT** (diffusion Transformer). Both need extra parts to understand time.

### U-Net for video

Image U-Nets only relate pixels inside one frame. For smooth motion we add two temporal layers:

- **Temporal attention:** each feature looks at the same feature in other frames.
- **Temporal convolution:** a 3D convolution (a small sliding filter over height, width and time) mixes neighbouring frames.

### DiT for video

DiT cuts the input into patches and runs a Transformer over them. Four parts change for video:

- **Patchify:** patches are 3D blocks covering space and time, not flat 2D squares.
- **Positional encoding:** each patch gets its place in space and time, as one number or as 3D coordinates.
- **Transformer:** predicts noise per patch, using the text prompt through cross-attention.
- **Unpatchify:** reshapes predicted noise back into the video latent shape.

**Choice: DiT.** U-Net is older and well tested (Stable Video Diffusion). DiT scales better and powers newer models such as Sora and Movie Gen.

![Diagram: DiT for video works on 3D patches of space and time (DiT for video)](images/chart-3cce74b6d1518030.png)

+ Noisy latent · video, not image
+ Patchify · 3D blocks
+ Position encoding · space and time place
+ Transformer
+ Unpatchify · noise shape · predicted noise
+ Text and timestep · cross-attention input
+ U-Net alternative · add temporal attention and 3D convolution
+ Teal blocks change for video · the rest works as in image DiT
+ Noisy latent → Patchify
+ Patchify → Position encoding
+ Position encoding → Transformer
+ Transformer → Unpatchify
+ Text and timestep → Position encoding

Only patchify, position encoding and unpatchify need video-aware changes.

### Training

One step is the same as for images (Chapter 9):

1. Pick a random timestep and add that much noise to the video latent.
2. DiT predicts the added noise, given the text and timestep.
3. Loss is the mean squared error between predicted and real noise.

### Two training challenges

**Challenge 1: not enough video-text data.** Images are far more plentiful. Two ways to use image-text pairs:

- Strategy 1: train on images and videos together (single stage).
- Strategy 2: pretrain on images, then finetune on videos (two stages).

The book picks Strategy 1 for simplicity; both work.

![Diagram: Two ways to use plentiful image data for video training (training strategies)](images/chart-19a8a20b4de4b634.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Strategy 1: one stage (chosen)
+ Video-text pairs
+ Image-text pairs
+ Joint training · mixed batches
+ DiT model · ready after one stage
+ Strategy 2: two stages
+ Image-text pairs
+ Image pretraining · stage 1
+ Video finetuning · stage 2, video-text pairs
+ DiT
+ Both let the model learn from hundreds of millions of image-text pairs.
+ Video-text pairs → Joint training
+ Joint training → DiT model
+ Image-text pairs → Image pretraining
+ Image pretraining → Video finetuning
+ Video finetuning → DiT

Strategy 1 trades a little flexibility for a simpler, single training run.

**Challenge 2: high compute cost.** Ways to cut it:

- Use an LDM and precomputed latents.
- Spatial super-resolution: generate 720p, upscale to 1080p or 4K.
- Temporal super-resolution: generate 12 FPS, interpolate to 24 FPS.
- Efficient attention and Mixture of Experts.
- Distributed training across many GPUs.

## 5. Evaluation

Benchmarks such as **VBench** and **Movie Gen Bench** supply a fixed prompt set to test motion, consistency and scene complexity. Offline checks cover three areas.

- **Frame quality:** score each frame alone with FID and Inception score, then average. Good frames can still flicker, so this is not enough.
- **Temporal consistency:** use **FVD** (Frechet Video Distance), the video version of FID.
- **Video-text alignment:** a CLIP-style score of how well the video matches its prompt.

### How FVD is computed

1. Generate many videos; collect a set of real videos.
2. Pass both sets through a pretrained I3D model and take features.
3. Compute the mean and covariance of each set’s features.
4. Take the Frechet distance between the two. **Lower is better.**

![Diagram: FVD compares real and generated videos in feature space (FVD calculation)](images/chart-b3eb41d1333433b8.png)

+ Real videos · reference set
+ Generated videos · from the model
+ I3D features · sees motion too
+ I3D features · same pretrained model
+ Mean, covariance · of real features
+ Mean, covariance · of generated features
+ FVD score · lower is better
+ FVD is the Frechet distance between the two feature distributions.
+ Real videos → I3D features · sees motion too
+ I3D features · sees motion too → Mean, covariance · of real features
+ Mean, covariance · of real features → FVD score
+ Generated videos → I3D features · same pretrained model
+ I3D features · same pretrained model → Mean, covariance · of generated features
+ Mean, covariance · of generated features → FVD score

Because I3D reads motion, FVD punishes flicker that frame-by-frame FID misses.

### Human and online evaluation

- **Human:** annotators see two videos from two models and pick the better one for text match, quality and consistency.
- **Online:** click-through rate, time on page, user feedback and conversion rate.

## 6. System design

Three pipelines work together.

### Data pipeline

Filters and standardizes images and videos, precomputes their latents, re-captions text, and stores caption embeddings.

### Training pipeline

Trains the model on the stored latents and embeddings.

### Inference pipeline

Most parts match Chapter 9. Steps in order:

1. User types a prompt (auto-complete helps).
2. **Prompt safety service** checks it. Unsafe means reject.
3. **Prompt enhancer** improves the prompt; the **text encoder** embeds it.
4. **Video generator** runs the LDM from random latent noise to a denoised latent.
5. **Visual decoder** turns the latent into pixels.
6. **Harm detector** checks the video. Unsafe means reject.
7. **Spatial super-resolution** upscales if needed.
8. **Temporal super-resolution** adds frames for smoother motion.
9. The video goes to the user.

New for video: the visual decoder and temporal super-resolution.

![Diagram: Inference pipeline with two safety gates (inference pipeline)](images/chart-b8067d64a0c92666.png)

*The text below describes the image above and may be incomplete or inexact.*

+ User prompt · with auto-complete
+ Prompt safety · gate 1
+ Prompt enhancer · richer text
+ Video generator · text encoder + LDM
+ Visual decoder · latent to pixels
+ Harm detector · gate 2
+ Super-resolution · spatial, then temporal
+ Video to user
+ Reject request 🟡
+ New for video: decoder and
+ temporal super-resolution
+ User prompt → Prompt safety
+ Prompt safety → Prompt enhancer
+ Prompt enhancer → Video generator
+ Video generator → Video generator
+ Harm detector → Super-resolution
+ Prompt safety ⇢ Reject request 🟡
+ Harm detector ⇢ Reject request 🟡
+ Super-resolution → Video to user

Unsafe prompts stop early; unsafe videos stop before reaching the user.

## 7. Interview takeaways

- Use a latent diffusion model: denoise compressed latents, decode at the end.
- Precompute video latents and caption embeddings before training.
- Add temporal attention, 3D convolution or 3D patches so frames stay consistent.
- Mix image-text and video-text data to fix data scarcity.
- Cut compute with super-resolution models, efficient attention and distributed training.
- Judge with FID per frame, FVD for motion, and human comparison.
- Check safety twice: the prompt before, the video after.
- Extra topics: variable durations, image-to-video, motion control, progressive distillation.
