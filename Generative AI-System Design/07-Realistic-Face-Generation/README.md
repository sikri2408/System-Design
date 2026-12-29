# GenAI system design: Chapter 7, Realistic Face Generation

28 Dec 2026 · @Gandharv Sikri

**A GAN turns random noise into a face in one fast step, because a generator and a discriminator train by competing.**

Running example: a studio wants a new, realistic 1024x1024 face for a game character, in under a second.

## 1. Problem and requirements

We build a system that generates realistic human faces for entertainment and content creation, with data collection as a possible later use.

| Topic | Requirement |
| --- | --- |
| Scope | Faces only, not full bodies |
| Diversity | Many ethnicities, ages and genders, to avoid bias |
| Attribute control | Skip at first; discuss later if time allows |
| Data | 70,000 licensed, public face images |
| Resolution | 1024x1024 |
| Speed | Under 1 second per face |

## 2. Frame it: pick a generator family

The user gives no real input. The model starts from a random noise vector (a list of random numbers) and turns it into a face image. With attribute control, the user could also pass age or hairstyle.

Four families are common:

- **VAE** (variational autoencoder): an encoder squeezes an image into a small latent vector, and a decoder rebuilds it. Simple and fast, but images look blurry and novelty is low.
- **GAN** (generative adversarial network): a generator makes images and a discriminator judges them. One pass makes an image, so it is fast. Training is unstable, but facial attributes can be edited.
- **Autoregressive:** treats an image as a sequence and writes it piece by piece with a Transformer. High quality and flexible inputs, but slow and huge.
- **Diffusion:** starts from noise and removes it step by step. Exceptional quality and stable training, but slow, since it takes many steps.

![Chart: Only GANs are both fast and able to edit facial attributes (scorecard · four approaches, seven traits)](images/chart-ffa1762e74564388.png)

*The text below describes the image above and may be incomplete or inexact.*

+ VAE · GAN (chosen) · Autoregressive · Diffusion
+ Image quality · Low (Unfavorable) · Moderate (Middle) · High (Favorable) · Exceptional (Favorable)
+ Generation speed · Fast (Favorable) · Fast (Favorable) · Slow (Unfavorable) · Slow (Unfavorable)
+ Training stability · Stable (Favorable) · Unstable (Unfavorable) · Stable (Favorable) · Stable (Favorable)
+ Control of output · Limited (Unfavorable) · Limited (Unfavorable) · Flexible (Favorable) · Moderate (Middle)
+ Facial editing · No (Unfavorable) · Yes (Favorable) · No (Unfavorable) · No (Unfavorable)
+ Novelty · Limited (Unfavorable) · Limited (Unfavorable) · High (Favorable) · High (Favorable)
+ Resource cost · Moderate (Middle) · Moderate (Middle) · High (Unfavorable) · High (Unfavorable)

Green is favorable, red unfavorable. The GAN column is the only one that is fast and supports facial editing.

**Choice: GAN.** It is fast enough for under a second, and its structured latent space lets us edit attributes such as hair, which is our optional requirement.

## 3. Data preparation

Four steps get 70,000 images ready for training:

1. **Remove weak images.** Drop low-resolution files and use ML models to filter out blurry ones.
2. **Augment.** Flip, rotate or adjust colors to show the model more variety and help it generalize.
3. **Resize and normalize.** Resize to 1024x1024 and scale pixel values to the range -1 to 1.
4. **Balance diversity.** Tag images by gender, age and other attributes with classifiers, then rebalance groups so the faces are not biased.

## 4. Model: two networks that compete

**Generator.** Takes a 100-number noise vector, reshapes it, and passes it through a stack of upsampling blocks. Each block grows the image and has three parts:

- **Transposed convolution:** the reverse of a convolution; it enlarges the feature map.
- **Normalization (batch norm):** rescales activations so training stays stable. Layer, instance and group norm are alternatives that normalize over different groups.
- **Non-linear activation:** ReLU, except the last block uses Tanh so pixels land in -1 to 1, matching the prepared data.

**Discriminator.** A binary classifier: downsampling blocks (Conv2D with stride 2 halves the size, plus batch norm and ReLU) feed a small head of one or two dense layers and a sigmoid. It outputs the probability that the image is real.

![Diagram: The generator makes faces; the discriminator judges them (GAN architecture · generator and discriminator)](images/chart-c540f755f79c5049.png)

+ Generator: noise in, face out
+ Noise vector · 100 random numbers
+ Upsample · transposed conv · norm + ReLU \[1\]
+ Upsample · transposed conv · norm + ReLU \[2\]
+ Last block · same, but Tanh · range -1 to 1
+ Fake face · 1024x1024
+ Face image · real or fake
+ Downsample · stride-2 conv · norm + ReLU \[1\]
+ Downsample · stride-2 conv · norm + ReLU \[2\]
+ Head · dense layers sigmoid
+ P(real) · 0 to 1
+ Real faces · 70,000 photos
+ The generator learns from the discriminator's verdict.
+ Noise vector → Upsample · transposed conv \[1\]
+ Upsample · transposed conv \[1\] → Upsample · transposed conv \[2\]
+ Upsample · transposed conv \[2\] → Last block
+ Last block → Fake face
+ Face image → Downsample · stride-2 conv \[1\]
+ Downsample · stride-2 conv \[1\] → Downsample · stride-2 conv \[2\]
+ Downsample · stride-2 conv \[2\] → Head
+ Head → P(real)
+ Fake face → Face image: the fake joins real faces at the judge · Discriminator: face in, real-or-fake out
+ Real faces → Face image

The fake face goes to the discriminator along with real photos, and its verdict is the training signal.

**Adversarial training.** The two train in turns, as a game: the generator tries to look real, and the discriminator tries to catch fakes. The turns must stay balanced, so neither side wins early.

![Diagram: The two networks train in turns; the other one is frozen (adversarial training · alternate, freeze the other)](images/chart-e39c9a6a2008f123.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Step 1: train the discriminator · goal: label real as real, fake as fake
  + Noise \[1\]
  + Generator · frozen
  + Fake · image \[1\]
  + Real · images
  + Discriminator · updating
+ Step 2: train the generator · goal: make it say fake is real
  + Noise \[2\]
  + Generator · updating
  + Fake · image \[2\]
  + Discriminator · frozen
+ Repeat both steps, taking turns, until the discriminator can no longer spot the fakes.
+ Noise \[1\] → Generator · frozen
+ Generator · frozen → Fake · image \[1\]
+ Fake · image \[1\] → Discriminator · updating
+ Real → Discriminator · updating
+ Noise \[2\] → Generator · updating
+ Generator · updating → Fake · image \[2\]
+ Fake · image \[2\] → Discriminator · frozen

Freezing one network while the other learns keeps each update focused on one goal.

**Loss.** The discriminator minimizes binary cross-entropy over real and fake images. The generator wants the discriminator to output 1 on fakes, so it maximizes log D(G(z)). Together they form the minimax loss.

```latex
\min_G \max_D \; \frac{1}{m}\sum_{i=1}^{m} \log D(x_i) + \frac{1}{n}\sum_{j=1}^{n} \log\bigl(1 - D(G(z_j))\bigr)
```

**Training problems and fixes**

| Problem | What happens | Common fixes |
| --- | --- | --- |
| Vanishing gradients | The discriminator gets too good, so the generator receives almost no learning signal | Modified minimax loss; Wasserstein loss |
| Mode collapse | The generator repeats the one image that fools the discriminator | Wasserstein loss; unrolled GAN |
| Failure to converge | A near-perfect generator leaves the discriminator at 50% accuracy, so its feedback turns useless | Normalization; separate learning rates; regularization; noise on discriminator inputs |

**Sampling.** The generator maps points of the latent space (all possible noise vectors) to faces. Random sampling explores the whole space for diversity. Truncated sampling stays near the center for more realistic but less varied faces. We choose random sampling.

## 5. Evaluation

Good generated faces must be both realistic (quality) and varied (diversity).

- **Inception score.** A pretrained Inception classifier labels each generated image across 1,000 classes. A sharp, peaked prediction means a clear, high-quality image. An average over all images that is spread out means diverse images. Higher is better.
- **FID (Fréchet Inception distance).** Compare real and generated images in feature space. Lower is better: it means the two sets look alike in quality and variety.
- **Human evaluation.** Show raters image pairs from two models and ask which looks more photorealistic. Metrics miss things like appeal.
- **Online metrics.** User feedback (surveys, ratings, comments) and latency from request to delivered image.

![Diagram: FID compares real and generated faces in feature space (FID · real vs generated feature statistics)](images/chart-42c3f24ea6d7d79a.png)

+ Fake faces · from generator
+ Inception v3 · pretrained
+ Features · deep layer \[1\]
+ Statistics · mean + covariance \[1\]
+ Real faces · training set
+ Inception v3 · same model
+ Features · deep layer \[2\]
+ Statistics · mean + covariance \[2\]
+ FID score · lower = better
+ FID is the Fréchet distance between the two sets of statistics.
+ A small distance means generated faces match real ones in quality and variety.
+ Fake faces → Inception v3 · pretrained
+ Inception v3 · pretrained → Features · deep layer \[1\]
+ Features · deep layer \[1\] → Statistics · mean + covariance \[1\]
+ Real faces → Inception v3 · same model
+ Inception v3 · same model → Features · deep layer \[2\]
+ Features · deep layer \[2\] → Statistics · mean + covariance \[2\]
+ FID score ← Statistics · mean + covariance \[1\], Statistics · mean + covariance \[2\]

Both image sets pass through the same frozen model, so only the faces differ.

## 6. System design

Four services work together:

1. **Face generator.** The inference pipeline: draw random noise, run the generator, return the face.
2. **Training service.** Trains the GAN with the adversarial loop on the prepared data.
3. **Evaluation service.** Scores a new model and decides whether it meets quality standards to replace the current one.
4. **Deployment service.** Ships the improved model with minimal downtime, then monitors how it performs.

![Diagram: A new model reaches users only after it passes evaluation (face generation system · serving and offline services)](images/chart-53656071cbe39cd3.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Online: generate a face
  + User request · new face please
  + Random noise · sample a vector
  + Generator · one forward pass
  + Face image · 1024x1024
+ Offline: train, check, ship
  + Face data · 70,000 images
  + Training · adversarial loop
  + Evaluation · FID + humans
  + Deployment · ship + monitor
+ Serving · Offline service · Data · Final output · Rejected model
+ User request → Random noise
+ Random noise → Generator
+ Generator → Face image
+ Face data → Training
+ Training → Evaluation
+ Evaluation → Deployment
+ Deployment → Generator: better model replaces the old one
+ Evaluation → Training: below standard: keep the old model, retrain

The serving path stays small and fast; evaluation gates what the deployment service may ship.

## 7. Interview takeaways

- Compare the four families on quality, speed, training stability and control, then justify the pick.
- GAN fits the speed and attribute-editing needs; its weak spot is unstable training.
- Know the three GAN failures (vanishing gradients, mode collapse, no convergence) and one fix for each.
- Use FID for quality plus diversity, and add human evaluation.
- Extra topics: StyleGAN, conditional GANs, style mixing, gradient penalty.
