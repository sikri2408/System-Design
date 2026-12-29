# GenAI system design: Chapter 5, Image Captioning

28 Dec 2026 · @Gandharv Sikri

**An image captioner pairs an image encoder (which turns pixels into a token sequence) with a text decoder (which writes the caption).**

Running example: a designer uploads a picture of a flower icon and the system suggests the name “A flower icon”.

## 1. Problem and requirements

- **Image type:** general everyday images, not medical or technical ones.
- **Use case:** suggest asset names to designers when they upload files, so captions must be short but clear.
- **Language:** English only.
- **Data:** 400 million image-caption pairs, not preprocessed. Some captions are in other languages, noisy, wrong or missing.
- **Speed:** 1 to 2 seconds is fine. Real time is not needed.
- **Unclear images:** if the content is ambiguous, skip the suggestion.

## 2. Frame as an ML task

The input is an image and the output is a short text. The model must first understand the picture, then write about it. So it has two parts:

- **Image encoder:** turns the image into numbers that capture its content.
- **Text decoder:** reads those numbers and writes the caption one token at a time.

Other approaches exist (BLIP-2, BLIP-3, InternVL), but this chapter uses the encoder-decoder design.

![Diagram: The encoder turns the image into tokens, the decoder writes the caption (image captioning model · encoder and decoder)](images/chart-9a3dde7723646e03.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Image · Uploaded asset
+ Image encoder · Pixels to tokens
+ Image tokens
+ Text decoder · Writes the caption
+ Caption · A flower icon
+ While writing, the decoder attends to different image tokens.
+ Image → Image encoder
+ Text decoder → Caption

## 3. Data

Not every pair is good for training, so captions and images are cleaned separately.

**Captions**

- Drop pairs with a non-English caption.
- Drop duplicate images and duplicate captions. Images are matched with perceptual hashing or an image encoder such as CLIP. Captions are matched exactly or by meaning.
- Drop irrelevant captions. A model like CLIP scores how well the text fits the image, and pairs below a threshold (for example 0.25) are removed.
- Summarize captions that are too long, since the output should be short.
- Tokenize with a subword method such as BPE.

**Images**

- Drop low-resolution images.
- Drop low-quality images (blurry, over or under exposed), using a quality scorer such as the LAION Aesthetics Predictor.
- Normalize pixel values to a range like 0 to 1, which makes training more stable.
- Resize every image to one fixed size without squashing it: scale the shorter side to the target size, then center-crop. For a 512 x 768 image and a 256 x 256 target, resize to 256 x 384, then crop to 256 x 256.

![Diagram: Resize keeps the aspect ratio, then a center crop makes it square (resize then center-crop · 512 x 768 to 256 x 256)](images/chart-6c9d8b3961c844e0.png)

*The text below describes the image above and may be incomplete or inexact.*

+ 1\. Original · 512 x 768
+ 2\. Resize · 256 x 384 · Top and bottom trimmed
+ 3\. Center-crop · 256 x 256

## 4. Model

### Image encoder

The encoder can output one vector for the whole image, or a sequence of tokens, one per region. A sequence is better: attention lets the decoder look at different parts of the image while it writes, so captions are more detailed and accurate.

|  | CNN-based | Transformer-based (ViT) |
| --- | --- | --- |
| Output | A grid of feature vectors (for example 3 x 3 x c), flattened into a sequence | A sequence of patch tokens |
| Strength | Good at local patterns: edges, textures, objects | Relates distant regions of the image |
| Weakness | Struggles with long-range links | Needs image-to-token steps |

We choose a Vision Transformer. Its steps:

1. **Patchify:** cut the image into equal patches, flatten each one, and project it to a vector.
2. **Positional encoding:** tell the model where each patch came from. It can be 1D or 2D (2D keeps the spatial layout), and learned or fixed. The original ViT uses learned 1D, and in practice teams test the options.
3. **Transformer blocks:** process the sequence.

![Diagram: Patchify turns an image into a token sequence for the Transformer (patchify · 16 patches become a token sequence)](images/chart-61930956dca86e5c.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Image 256 x 256, cut into 16 patches
+ Patch tokens (first 8 of 16 shown) · ...
+ Position info added to every token, so the model knows where each patch sat
+ Each patch is flattened and projected to a vector. The sequence then enters the Transformer.

### Text decoder

A decoder-only Transformer writes the caption one token at a time, using the image tokens and the words written so far.

### Training

- **Start from pretrained parts.** Instead of training an image encoder from scratch, use a strong pretrained vision model such as CLIP or ViT.
- **Supervised finetuning.** Train the encoder and decoder together on the 400 million image-caption pairs. The encoder learns to capture what matters, and the decoder learns to turn the image tokens into a caption.
- **Goal and loss:** next-token prediction with cross-entropy loss, as in earlier chapters.

### Sampling

Captions are generated token by token, and we use beam search to get a coherent, consistent caption.

## 5. Evaluation

Validation data holds images the model never saw, each with several human-written reference captions. Several references help both training (the model learns many ways to describe an image) and evaluation (a fairer comparison).

**CIDEr** is the main metric here. It rewards captions that agree with many references, not just one:

1. Turn the generated caption and each reference into TF-IDF vectors. TF-IDF gives high weight to words that are frequent in this caption but rare overall.
2. Compute the cosine similarity between the generated caption and each reference.
3. Average the scores.

Pros: it rewards consensus, weights important words, and is robust to wording differences. Cons: it is costly on large sets, depends on good references, penalizes accurate but novel phrases, and ignores meaning (“coffee on top of the table” and “table on top of the coffee” look alike).

![Chart: CIDEr averages the similarity to each reference caption (CIDEr worked example · 3 references, average 0.570)](images/chart-49799b7d04b67472.png)

+ Generated caption: Tulip with leaves
+ Ref 1: Blooming tulip with leaves: 0.688
+ Ref 2: A blooming tulip: 0.257
+ Ref 3: Single tulip with leaves: 0.766
+ Average 0.570
+ Bars show cosine similarity of TF-IDF vectors. Closer to 1 means more alike.

## 6. System design

Three components:

1. **Image preprocessing.** Resize to the standard size, convert to a consistent format and standardize pixel values.
2. **Caption generator.** Runs the trained model with beam search. If the caption’s probability is below a confidence threshold, no suggestion is shown. This covers the ambiguous-image requirement.
3. **Post-processing.** Replaces biased or gendered terms with neutral ones, for fairness.

![Diagram: Captions below a confidence threshold are never shown (captioning system · confidence gate skips weak captions)](images/chart-ca1aaa0f3ae6d6bb.png)

+ Image · Uploaded
+ Preprocess · Resize, scale
+ Generator · Beam search
+ Confidence · Sure enough?
+ Post-process · Fair wording
+ Suggestion · Short name
+ No suggestion · Ambiguous image 🟡
+ Image → Preprocess
+ Preprocess → Generator
+ Generator → Confidence
+ Confidence → Post-process
+ Post-process → Suggestion
+ Confidence ⇢ No suggestion: below threshold 🟡

## 7. Interview takeaways

- Frame it as image encoder plus text decoder, and explain why a token sequence beats a single vector.
- Compare CNN and ViT encoders, and describe patchify and positional encoding.
- Clean image and caption data separately, using CLIP-style scoring to drop mismatched pairs.
- Know CIDEr: TF-IDF, cosine similarity, average across references.
- Use a confidence threshold to skip weak suggestions, and post-process for fairness.
- Extra topics: visual question answering, other domains, multiple languages, edge deployment, BLIP-2 and BLIP-3.
