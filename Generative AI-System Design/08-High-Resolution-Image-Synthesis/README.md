# GenAI system design: Chapter 8, High-Resolution Image Synthesis

28 Dec 2026 · @Gandharv Sikri

**An autoregressive model turns an image into discrete tokens, predicts them one by one with a Transformer, then decodes them back into pixels.**

Running example: a user asks for one new 1024x1024 image, with no text prompt, and gets it in about five seconds.

## 1. Problem and requirements

We build a system that generates detailed, varied images in seconds.

| Topic | Requirement |
| --- | --- |
| Conditioning | None for now (no text prompt), but the design should allow prompts later |
| Resolution | 1024x1024 or 2048x2048, chosen by the user |
| Speed | Real time is not needed; aim for about 5 seconds per image |

## 2. Frame it: pick an approach that scales to high resolution

The input is just a request for a new image. The output is a high-resolution image.

- **VAEs and GANs** struggle at 512x512 pixels and above. The decoder grows so powerful that it ignores the latent input (called posterior collapse), so images lose diversity.
- **Diffusion models** can reach high resolution, but standard ones can take several minutes per image.
- **Autoregressive models** generate an image as a sequence of tokens. Done pixel by pixel they are slow, because each pixel depends on all earlier ones. Generating chunk by chunk with a Transformer finishes in seconds.

![Diagram: Only autoregressive models reach high resolution in seconds (approach choice · three candidates, one pick)](images/chart-434e69b1b17e594a.png)

+ The goal · 1024 to 2048 pixels · about 5 seconds
+ VAE and GAN · posterior collapse above about 512x512 pixels · Rejected 🟡
+ Diffusion · many denoising steps: several minutes per image · Too slow here 🟡
+ Autoregressive · chunk-by-chunk tokens: seconds per image · Chosen
+ The goal → VAE and GAN
+ The goal → Diffusion
+ The goal → Autoregressive

Each family is checked against the same goal; only one meets both the size and the speed target.

**Choice: autoregressive.** Chapter 9 covers diffusion in detail.

The approach has two models: an **image tokenizer** (image to discrete tokens and back, trained on its own) and an **image generator** (a decoder-only Transformer that predicts the next token).

## 3. Data preparation

1. **Clean and normalize.** Remove low-resolution and low-quality images, then resize everything to 1024x1024.
2. **Tokenize.** After the tokenizer is trained, convert about 5 million training images into sequences of discrete tokens. This step builds the generator’s training data; it does not train the tokenizer.

## 4. Model: tokenizer and generator

**Image tokenizer (VQ-VAE).** A VAE variant with three parts:

- **Encoder:** a CNN (convolutions plus ReLU) that squeezes the image into a small grid of feature vectors.
- **Quantizer:** replaces each vector with the closest entry in a codebook, a learned table of k vectors. The entry’s integer ID is the token. This forces the model to use the latent space, which avoids posterior collapse, and gives the Transformer a finite set of choices. The codebook is its only parameter. The lookup has no gradient, so the decoder’s gradient is copied straight to the encoder output.
- **Decoder:** a CNN with transposed convolutions that rebuilds the image from tokens.

![Diagram: The tokenizer turns an image into integer tokens and back (image tokenizer · encoder, quantizer, decoder)](images/chart-e9d99b51cfd09fb8.png)

+ Image · 1024x1024
+ Encoder · CNN · conv + ReLU
+ Quantizer · nearest · codebook entry
+ 6 · 27 · 8
  + 40 · 97 · 41
  + 26 · 39 · 72
+ Token IDs
+ one per patch
+ Decoder · CNN · transp. conv
+ Image · rebuilt
+ Codebook · k learned vectors
+ Serving needs only the decoder; the encoder is used in training and to tokenize the data.
+ Image · 1024x1024 → Encoder
+ Encoder → Quantizer
+ Quantizer → 6
+ 6 → Decoder
+ Decoder → Image · rebuilt
+ Codebook → Quantizer

The quantizer is the bridge: it turns continuous vectors into the integer tokens the Transformer predicts.

**Tokenizer training.** It is self-supervised: no labels, just rebuild the input image. We train on about 5 million images, plus public sets such as LAION-400M, to learn a richer codebook. The overall loss is a weighted sum of four losses, with weights tuned by experiment.

| Loss | What it enforces |
| --- | --- |
| Reconstruction (mean squared error) | Rebuilt pixels match the original |
| Quantization | Encoder output stays close to its chosen codebook entry |
| Perceptual | VGG features match, so content and style survive |
| Adversarial | A patch-based discriminator cannot tell rebuilt from real |

![Diagram: Four losses train the tokenizer to rebuild images faithfully (tokenizer training · four losses)](images/chart-2ff4c570b059352e.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Image · original
+ Encoder · CNN
+ Quantizer · codebook
+ Decoder · CNN
+ Rebuilt · image
+ Discriminator · patch-based (Adversarial loss)
+ Adversarial loss
+ make it say real
+ Overall loss = weighted sum of the four, with weights tuned by experiment.
+ Image → Encoder
+ Encoder → Quantizer
+ Quantizer → Decoder
+ Decoder → Rebuilt
+ Rebuilt → Discriminator
+ Image — Rebuilt: Reconstruction loss: rebuilt pixels match the original
+ Encoder — Quantizer: Quantization loss: encoder output near its codebook entry
+ Image — Rebuilt: Perceptual loss: VGG features of original and rebuilt match

Each loss compares a different pair, so together they keep pixels, codes, content and realism in line.

**Image generator.** A decoder-only Transformer. It looks up each token’s codebook embedding, runs stacked blocks of multi-head attention, feed-forward layers and normalization, and a prediction head outputs a probability for every codebook token. It trains on next-token prediction with cross-entropy loss against the true next token.

**Sampling.** Generation is a loop:

1. Pick a random codebook token as the seed.
2. Feed the sequence so far to the generator and get probabilities for the next token.
3. Choose one with top-p sampling and append it.
4. Repeat until the image is full. With 64x64-pixel blocks, a 1024x1024 image needs 256 tokens.
5. Reshape the tokens into a grid and run the tokenizer’s decoder to get pixels.

![Diagram: The generator predicts one token at a time, then the decoder paints the image (sampling loop · predict, pick, append, decode)](images/chart-bac2c55751577917.png)

*The text below describes the image above and may be incomplete or inexact.*

+ 6
+ 27
+ 8
+ 40
+ ?
+ ...
+ 72
+ seed (random) · token 256
+ Image generator · Transformer
+ Probabilities · for every token
+ Top-p sampling · choose one token
+ Reshape · tokens into a grid
+ Tokenizer decoder · tokens to pixels
+ Image · 1024x1024
+ Each token stands for a 64x64-pixel block.
+ 1024x1024 pixels = 256 blocks = 256 generation steps.
+ 8 → Image generator: sequence so far
+ Image generator → Probabilities
+ Probabilities → Top-p sampling
+ Top-p sampling → ?: next token · append to the sequence
+ 72 → Reshape: all 256 tokens done
+ Reshape → Tokenizer decoder
+ Tokenizer decoder → Image

The loop runs 256 times for a 1024x1024 image; only then does the decoder run, once.

## 5. Evaluation

Metrics follow Chapter 7.

- **Offline quality:** Inception score and FID (Fréchet Inception distance) with a pretrained Inception v3 model, plus human evaluation where raters compare image pairs for realism and look.
- **Offline cost and speed:** time to generate one image, and cost per generation, which depends on model size, resolution and hardware.
- **Online:** user feedback, periodic surveys, subscription rate and churn rate.

## 6. System design

Three services run in order:

1. **Generation service.** Takes the user request and calls the image generator to produce a sequence of tokens.
2. **Decoding service.** Calls the tokenizer’s decoder to turn tokens into an image. Only the decoder is deployed; the encoder is needed in training only.
3. **Super-resolution service.** Used for 2048x2048 requests: a pretrained model upscales the 1024x1024 image by 2x.

Generation and decoding are separate because the generator and tokenizer are different models with different compute needs and latencies, so each scales on its own.

![Diagram: Super-resolution runs only for 2048x2048 requests (system design · generation, decoding, super-resolution)](images/chart-b4d63ffde9f6ccc1.png)

+ User · asks for 1024 or 2048
+ Generation · service · makes tokens
+ Decoding · service · rebuilds image
+ Super-res · service · pretrained, 2x
+ Image · result
+ Generator · decoder-only
+ Tokenizer · decoder part
+ Generator and decoder are different models, so each service scales on its own.
+ The tokenizer's encoder is not deployed; it is only needed in training.
+ User → Generation
+ Generation → Decoding: tokens
+ Decoding → Super-res: 1024 px
+ Super-res → Image: 2048 px
+ Decoding → Image: user asked for 1024 px: skip super-resolution
+ Generation ↔ Generator
+ Decoding ↔ Tokenizer

A 1024 px request skips the last service; a 2048 px request goes through it.

## 7. Interview takeaways

- Explain why VAEs and GANs fail at high resolution (posterior collapse) and why diffusion is slow here.
- Autoregressive generation works on tokens, so it needs a tokenizer with a codebook.
- Name the four tokenizer losses and what each protects.
- Keep the generator and decoder as separate services.
- Extra topics: text conditioning, image completion, temperature for diversity versus fidelity, progressive growing.
