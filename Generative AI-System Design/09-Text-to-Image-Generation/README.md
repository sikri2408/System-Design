# GenAI system design: Chapter 9, Text-to-Image Generation

28 Dec 2026 · @Gandharv Sikri

**A diffusion model starts from pure noise and removes it step by step, guided by the text prompt, until a clear image appears.**

Running example: a user types “A boat on an ocean” and gets a 1024x1024 picture in about 10 seconds.

## 1. Problem and requirements

We build a system where users describe an image in text and the model draws it. DALL-E 3, Imagen and Firefly are real examples.

| Topic | Requirement |
| --- | --- |
| Resolution | 1024x1024 |
| Language | English first; the design should adapt to other languages later |
| Training data | About 500 million image-caption pairs from user assets, most with captions |
| Prompt length | Up to 128 words, detailed prompts allowed |
| Speed | Near real time; about 10 seconds per image |
| Range of images | Realistic landscapes, portraits, abstract and conceptual art |
| Fairness | Avoid bias by age, race and gender first |
| Safety | Filters against offensive, inappropriate or harmful images |

## 2. Frame it: autoregressive or diffusion

Input: a text prompt with scenes, objects, colors, styles. Output: an image that follows the prompt. This is a multimodal task (text in, image out) with two main approaches.

- **Autoregressive** (DALL-E, Muse): text tokens and image tokens form one sequence, and the model predicts image tokens one by one.
- **Diffusion** (Imagen, DALL-E 2, Stable Diffusion): start from random noise and gradually turn it into a clear image. A text encoder such as CLIP or T5 turns the prompt into an embedding that steers each step.

| Factor | Autoregressive | Diffusion |
| --- | --- | --- |
| Implementation | Simpler; every step gives a learning signal in one pass | Less efficient; samples a noise level per training example; many refinement steps |
| Image quality | Good | Better detail and realism |
| Speed vs quality | Hard to adjust after training | Easy: more steps give better images but take longer |

**Choice: diffusion**, to prioritize exceptional image quality.

## 3. Data preparation

About 500 million image-caption pairs need cleaning before training.

**Images**

- **Filter.** Drop images under a size threshold (for example 64x64), remove duplicates, remove harmful or NSFW images with detection models, and remove unattractive ones with aesthetic-scoring models.
- **Standardize.** Resize so the smaller side matches the model input (for example 128), keeping the aspect ratio, then center-crop to a square. Scale pixel values to \[0, 1\] or \[-1, 1\].

**Captions**

- **Fill gaps.** For images with no caption or a non-English one, generate a caption with a captioning model such as BLIP-3 (Chapter 5 builds one).
- **Repair weak captions.** CLIP scores how well each caption fits its image. Below a threshold, replace it with a generated caption.
- **Drop poor pairs.** After repair, remove pairs whose CLIP score is still low, so the model only sees captions that describe their images.

## 4. Model: denoise step by step

**Architecture.** At each step the network gets a noisy image, the step number and the text embedding, and predicts the noise to remove. Two designs are common.

- **U-Net.** Downsampling blocks shrink height and width while adding channels (convolution, batch norm, activation). Upsampling blocks reverse this (transposed convolution, batch norm, activation) until the output, the predicted noise, matches the input size. Cross-attention layers inject the text: queries come from the image features, keys and values come from the text embeddings.
- **DiT (Diffusion Transformer).** Splits the noisy image into patches (patchify), adds positional encoding, runs a Transformer that also takes conditions such as the prompt, then reassembles the patches (unpatchify) into the predicted noise. It is inspired by the Vision Transformer; Chapter 11 goes deeper.

![Diagram: The U-Net shrinks the image, then rebuilds it, with the prompt steering every block (U-Net · down, bottleneck, up, with text cross-attention)](images/chart-48c8a065c914bef2.png)

*The text below describes the image above and may be incomplete or inexact.*

+ skip connections carry fine detail across
+ bottleneck
+ noisy image in · predicted noise out
+ Text embedding · T5 or CLIP
+ Downsampling: smaller, more channels
+ Upsampling: bigger, fewer channels
+ Cross-attention: queries from image features, keys and values from text embeddings.

The text embedding reaches every block, so the prompt shapes the noise guess at every scale.

**Training: two processes.**

- **Forward (noising):** add noise to a clean image over many steps t, often up to about 1,000, until it is pure noise. No ML model is involved.
- **Backward (denoising):** a model learns to reverse this by predicting the noise at each step and removing it.

![Diagram: Diffusion learns to reverse a noising process (diffusion · forward noising, backward denoising)](images/chart-0d906eb0a2256c0f.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Forward: add noise (no ML model)
+ Clean image
+ Some noise \[1\]
+ Mostly noise \[1\]
+ Pure noise \[1\]
+ Backward: remove noise (the model learns this)
+ Pure noise \[2\]
+ Mostly noise \[2\]
+ Some noise \[2\]
+ New image
+ Text prompt
+ Clean image → Some noise \[1\]: add noise
+ Some noise \[1\] → Mostly noise \[1\]: add noise
+ Mostly noise \[1\] → Pure noise \[1\]: add noise
+ Pure noise \[2\] → Mostly noise \[2\]: denoise · Text prompt
+ Mostly noise \[2\] → Some noise \[2\]: denoise · Text prompt
+ Some noise \[2\] → New image: denoise · Text prompt

The forward path is fixed math; only the backward path needs a trained model, guided by the prompt.

One training example goes through four steps:

1. **Add noise.** Pick a random step t and compute the noisy image directly from the clean one, with no step-by-step loop. Later steps add more noise.
2. **Prepare conditions.** Turn the caption into a text embedding and pass the step number t.
3. **Predict noise.** The U-Net or DiT predicts the noise from the noisy image, t and the text.
4. **Compute loss.** Mean squared error between the true noise and the predicted noise.

![Diagram: One training step: add noise, predict it, compare (training step · four stages)](images/chart-8fd829cd931f4d14.png)

+ Clean image · from the data
+ 1 Add noise · random step t
+ Noisy image · plus step t
+ True noise · what we added
+ 4 Loss (MSE) · true vs predicted
+ 3 Predict noise · U-Net or DiT
+ Caption · from the data
+ 2 Text encoder · T5 or CLIP
+ Text embedding · prompt as numbers
+ The model only ever sees the noisy image, the step and the text; it learns to guess the noise.
+ Clean image → 1 Add noise
+ 1 Add noise → Noisy image
+ 1 Add noise → True noise
+ True noise → 4 Loss (MSE)
+ Noisy image → 3 Predict noise
+ Caption → 2 Text encoder
+ 2 Text encoder → Text embedding
+ Text embedding → 3 Predict noise
+ 3 Predict noise → 4 Loss (MSE)

The true noise is known because we added it, so the loss is a plain comparison.

```latex
x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon \qquad L = \mathbb{E}\,\bigl\lVert \epsilon - \epsilon_\theta(x_t, t, c) \bigr\rVert^2
```

Predicting the noise works better than predicting the clean image directly.

**Sampling.** Start from a random-pixel image, then repeat: predict the noise, remove a little, get a clearer image. Plain sampling has two problems, and each has a standard fix:

- **Weak match to the prompt** is fixed by classifier-free guidance (CFG). The model is trained both with and without the prompt, and at sampling time we boost the prompt-conditioned prediction relative to the unconditioned one.
- **Slow sampling** is eased by algorithms such as DDIM, which cut roughly 1,000 steps to as few as 20 while keeping quality.

![Diagram: Every step makes two noise guesses and pushes toward the prompt (sampling · CFG and fewer steps)](images/chart-77a7adde7808e97b.png)

+ Noisy image · start: random
+ Model + prompt · noise guess A
+ Model, no prompt · noise guess B
+ Combine (CFG) · boost A minus B
+ Clearer image · noise removed
+ DDIM: cuts about 1,000 steps to as few as 20.
+ CFG: the model is trained with and without the prompt, so it can make both guesses.
+ Noisy image → Model + prompt
+ Noisy image → Model, no prompt
+ Combine (CFG) → Clearer image
+ Clearer image → Noisy image: repeat until the image is clear
+ Combine (CFG) ← Model + prompt; Model, no prompt

The loop repeats every step; CFG sharpens each step, and DDIM cuts how many steps are needed.

**Scale challenges.** These models are huge; DALL-E 2 has about 3.5 billion parameters. Training and serving need tricks:

| Challenge | Mitigation |
| --- | --- |
| GPU memory and compute in training | Mixed precision (16-bit and 32-bit numbers); model and data parallelism (FSDP, DeepSpeed) |
| Costly pixel-space training | Latent diffusion: denoise in a smaller latent space (Chapter 11) |
| Slow generation | Fewer sampling steps, distillation, quantization (see system design) |

## 5. Evaluation

Use DrawBench, a curated prompt set that tests object composition, interactions and context. Judge three things: quality, diversity, and image-text alignment.

- **Quality and diversity:** Inception score and FID, as in Chapter 7.
- **Image-text alignment:** CLIPScore. CLIP has a text encoder and an image encoder trained so matching pairs land close together. The score measures how close the image embedding is to the prompt embedding; higher is better.
- **Human quality check:** raters see a generated and a reference image and pick the more photorealistic one. Quality is how often the generated image wins.
- **Human alignment check:** raters see an image and caption and answer “does the caption describe the image?” Yes, somewhat and no score 100, 50 and 0; average the scores.

Online metrics:

| Group | Metrics |
| --- | --- |
| Engagement | Click-through rate, time on page, conversion rate, user feedback |
| Performance | Latency, throughput, resource utilization |
| Cost | Average cost per user per month; unhappy users regenerate the same prompt, which raises cost |

## 6. System design

Four pipelines surround the model:

1. **Data pipeline.** Removes inappropriate images, standardizes the rest, checks captions, and uses T5 to precompute and cache caption embeddings. It also collects new prompts, generated images and feedback for future training.
2. **Training pipeline.** Trains on the latest data so the model keeps up with recent prompts. An evaluation step checks that a new model meets the quality bar before it ships.
3. **Model optimization pipeline.** Makes serving cheaper: compression (quantization, pruning), distillation into a smaller model, and faster sampling algorithms.
4. **Inference pipeline.** Handles each user request:
   - **Prompt safety service:** a text classifier rejects prompts that break usage policy, such as violence, hate or nudity.
   - **Prompt enhancement:** rewrites a short prompt into a clearer, more detailed one.
   - **Image generation:** the T5 text encoder embeds the prompt and the diffusion model makes one or more images.
   - **Harm detection:** blocks any generated image that still shows violence or nudity.
   - **Super-resolution:** diffusion models are usually trained at low resolution, so a cascade of upscalers raises it, for example 64 to 256 to 1024 pixels.

![Diagram: Safety checks wrap generation, and upscalers run last (inference pipeline · safety, generation, upscaling)](images/chart-5162cd0cc5bd4d95.png)

*The text below describes the image above and may be incomplete or inexact.*

+ unsafe images blocked
+ User prompt · auto-complete helps
+ Prompt safety · text classifier
+ Enhancement · adds clear detail
+ Image generation · T5 + diffusion
+ Harm detection · checks the image
+ Super-res 1 · 64 to 256 px
+ Super-res 2 · 256 to 1024 px
+ Final image · 1024x1024
+ Safety gate · Generation · Upscaling · Final output
+ User prompt → Prompt safety
+ Prompt safety → Enhancement
+ Enhancement → Image generation
+ Image generation → Harm detection: generated image
+ Harm detection → Super-res 1
+ Super-res 1 → Super-res 2
+ Super-res 2 → Final image
+ Prompt safety → Prompt safety: rejected prompts stop here
+ Harm detection → unsafe images blocked

A request passes two safety gates, one on the prompt and one on the image, around the generation step.

## 7. Interview takeaways

- Defend diffusion over autoregressive: better detail and a speed-quality dial, at the cost of many steps.
- Explain training in one line: add noise to a real image, predict that noise, minimize mean squared error.
- Name CFG for prompt fidelity and DDIM for fewer steps.
- Mention safety twice: filter prompts before generation and images after.
- Extra topics: consistency models, RLHF, inpainting and outpainting, personalization.
