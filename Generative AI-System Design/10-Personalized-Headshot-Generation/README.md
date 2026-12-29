# GenAI system design: Chapter 10, Personalized Headshot Generation

28 Dec 2026 · @Gandharv Sikri

**Teach a pretrained text-to-image model who you are with a handful of photos, then ask it for professional headshots of you.**

Running example: John uploads 15 selfies and gets a set of LinkedIn-style headshots by email within an hour.

## 1. Problem and requirements

A normal text-to-image model can draw “a man reading a book”, but not your friend John. Personalization teaches the model one specific person. We build a service that makes professional headshots of that person.

| Topic | Requirement |
| --- | --- |
| Use | Business profile photos, such as LinkedIn |
| Input | 10 to 20 photos of the user, with varied poses and angles, face visible |
| Bad photos | Detect them (too dark, no face) and ask the user for better ones |
| Output | 1024x1024 headshots |
| Controls | No attribute control and no user text prompts |
| Starting point | A pretrained generic text-to-image model |
| Delivery | Ready within about an hour; user is notified by email |

## 2. Frame it: how to personalize a diffusion model

Input: the user’s photos. Output: headshots of that person. We start from a pretrained diffusion-based text-to-image (T2I) model and personalize it in one of two ways.

- **Tuning-free.** Finetune the T2I model together with a visual encoder once. For a new person the encoder reads a reference image (even a single one) and injects its features into the model. No per-person training, so serving is simpler. Meta’s Imagine Yourself is an example.
- **Tuning-based.** Finetune the T2I model separately for each person. Three common methods follow.

![Diagram: Tuning-free trains once; tuning-based trains for every person (tuning-based vs tuning-free personalization)](images/chart-0c611ce19e6f17f7.png)

+ Tuning-based: finetune per person
+ Pretrained · generic T2I model
+ Finetune · for this person
+ Personalized · model, one each
+ Headshots · of that person
+ A new finetune is needed for every new person.
+ Tuning-free: train once, serve everyone
+ New photo · even a single one
+ Visual encoder · reads the face
+ T2I model · weights unchanged
+ Headshots · no new training
+ encoder and model are finetuned together once, then reused for everyone
+ Pretrained → Finetune
+ Finetune → Personalized
+ Personalized → Headshots · of that person
+ New photo → Visual encoder
+ Visual encoder → T2I model
+ T2I model → Headshots · no new training

Tuning-free shifts the cost to one shared training run; tuning-based pays it again for each person.

**Textual inversion.** Add one new special token for the subject and learn only its embedding. Everything else stays frozen. It is light and keeps the base model intact, but one token struggles to hold fine facial detail.

**DreamBooth.** Finetune the whole diffusion model. Two ideas make it work:

- **Rare-token identifier.** A word like “\[V\]” names the person. A common word would carry old meanings; a made-up string might be split into letters with their own meanings. A rare token is distinct, yet the tokenizer treats it as one unit.
- **Class-specific prior preservation loss.** Updating every layer risks overfitting: a model trained on one dog forgets how to draw other dogs. This loss keeps the general class (here, people) intact.

It learns details well from few images, but needs several gigabytes of storage per subject and lots of GPU memory.

**LoRA.** Freeze the original weights and train small low-rank matrices added to existing layers. Only a few megabytes are stored per subject, and the base model is preserved. It learns fewer details than DreamBooth, because far fewer parameters change.

```latex
W' = W + \Delta W, \qquad \Delta W = A B, \qquad \text{extra parameters} = r\,(d_{in} + d_{out}) \ll d_{in} \cdot d_{out}
```

![Diagram: The three methods differ in what they train (textual inversion vs DreamBooth vs LoRA)](images/chart-45413b1fda0a03b8.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Textual inversion · stored per person · one token embedding · subject detail learned · Low
  + New token embedding · trained
  + Diffusion model · frozen
+ DreamBooth · stored per person · several GB · subject detail learned · High
  + Rare token \[V\] · frozen
  + Diffusion model · all weights trained
+ LoRA · stored per person · a few MB · subject detail learned · Moderate
  + Rare token \[V\] · frozen
  + Diffusion model · frozen
    + low-rank matrices (Trained)

The more a method trains, the more detail it captures and the more it must store per person.

|  | Textual inversion | LoRA | DreamBooth |
| --- | --- | --- | --- |
| Learning effectiveness | Low | Moderate | High |
| Storage needed | Low | Moderate | High |
| Training resources | Low | Moderate | High |
| Keeps the original model’s abilities | Yes | Yes | No |

**Choice: DreamBooth**, for three reasons.

1. **Best identity preservation.** It captures the most subject detail.
2. **Training time is acceptable.** Finetuning fits within the one-hour delivery limit.
3. **No storage worry.** We deliver headshots and do not need to keep each personalized model.

## 3. Data preparation

We have only 10 to 20 photos, so three steps stretch them:

1. **Resize.** Diffusion models need fixed input sizes, so scale every upload to one uniform size.
2. **Augment.** Mirror, slightly rotate and scale the photos to expand the tiny dataset.
3. **Add generic faces.** Training on one person alone causes overfitting and forgetting. Mix in a larger set of generic face images, produced by a pretrained diffusion model with prompts such as “an image of a person”.

## 4. Model: finetune with two losses

**Architecture.** DreamBooth finetunes a pretrained diffusion model with a U-Net that already outputs 1024x1024 images, as in Chapter 9.

**Training.** Same recipe as training a diffusion model: add noise at a random step, encode the caption and step as conditions, predict the noise. The data has two groups:

- Subject photos, captioned “An image of a \[V\] person”.
- Generic faces, captioned “An image of a person”.

**Loss.** The model must draw people in general and also this one person, so two losses are combined:

- **Reconstruction loss:** compares generated results with the real photos of the subject. It preserves identity.
- **Class-specific prior preservation loss:** compares generated images with generic faces. It keeps general human traits and stops overfitting to one identity.

```latex
\text{Overall loss} = \alpha \cdot \text{reconstruction loss} + \beta \cdot \text{prior preservation loss}
```

The weights alpha and beta are hyperparameters that trade identity strength against general ability.

![Diagram: Two losses balance one identity against people in general (DreamBooth training · two losses)](images/chart-eca8b584f8c9a699.png)

+ Subject photos · tagged with \[V\]
+ Generic faces · from a base model
+ Diffusion model · finetuned
+ Reconstruction loss · keeps identity
+ Prior preservation · keeps people general
+ Overall loss · alpha x reconstruction · + beta x prior
+ Reconstruction pulls the model toward this person; prior preservation stops it forgetting people in general.
+ Subject photos → Diffusion model
+ Generic faces → Diffusion model
+ Diffusion model → Reconstruction loss
+ Diffusion model → Prior preservation
+ Overall loss ← Reconstruction loss, Prior preservation

Both losses update the same model; alpha and beta set which one pulls harder.

**Sampling.** Users give no prompts, so we write a fixed set of professional prompts that include the identifier, for example “A professional headshot of \[V\] smiling in front of a plain white background” and “A close-up of \[V\] with a neutral expression, wearing formal attire”. Each starts from random noise and is denoised step by step with classifier-free guidance (Chapter 9).

## 5. Evaluation

Three things must hold: the image follows the prompt (text alignment), looks realistic (image quality), and shows the same person (image alignment).

| Metric | What it measures | Note |
| --- | --- | --- |
| CLIPScore | Image against its text prompt | Checks the headshot matches the prompt |
| CLIP image score | Cosine similarity between CLIP image embeddings of generated and real photos | Semantic similarity; may ignore details such as jacket color |
| DINO score | Same comparison with DINOv2 features | Sees fine visual detail, so better for comparing two images |
| Facial similarity | Face-recognition embeddings of generated vs real faces | Needed because CLIP and DINO can score two different people as similar |

Higher is better on all four. Online, track user feedback (a 1 to 5 satisfaction rating after delivery) and the conversion rate to paid service: new paying customers divided by users who engaged.

## 6. System design

Three pipelines cover the work.

1. **Data pipeline.** Prepares two image sets. For the subject, quality assessors check each upload: face detection, face recognition, facial expression, blur detection and other quality heuristics. If more than 15 good images remain, they go to data preparation. If not, the user is asked to upload more. For generic faces, a pretrained diffusion model generates images from general prompts.
2. **Training pipeline.** Finetunes the pretrained diffusion model on the prepared images to make the personalized model.
3. **Inference pipeline.** The image generator uses the personalized model and the hand-written prompts, one image per prompt. A quality assessment service checks each image; a failed one is regenerated from different initial noise. Passing images go to an uploader service, which delivers them to the user.

![Diagram: Data preparation filters uploads before training (data pipeline)](images/chart-c5368e04b3da3db1.png)

*The text below describes the image above and may be incomplete or inexact.*

+ User uploads · 10-20 photos (User data)
+ Quality assessors · face, blur, expression (Checks)
+ Enough images? · more than 15 (Checks)
+ Data preparation · crop, resize, caption
+ Generic prompts · a photo of a person (Generic data)
+ Generic images · made by pretrained model (Generic data)
+ User uploads → Quality assessors
+ Quality assessors → Enough images?
+ Enough images? → Data preparation: Yes
+ Generic prompts → Generic images: pretrained diffusion model
+ Enough images? ⇢ User uploads: No: ask the user for more photos 🟡

Bad or too few photos are caught before any training time is spent.

![Diagram: Train once per user, then generate and check headshots (training and inference pipeline)](images/chart-5cb7ec2d71f2fe4b.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Training
+ Pretrained T2I model · Inference
+ Prepared images · subject and generic
+ Model trainer · DreamBooth finetune
+ Personalized model · knows this person
+ Prompts with \[V\] · hand-engineered
+ Image generator · random initial noise
+ Quality check · meets quality?
+ Uploader service · sends to the user
+ Prepared images → Model trainer
+ Model trainer → Personalized model
+ Prompts with \[V\] → Image generator
+ Image generator → Quality check
+ Quality check → Uploader service: Yes
+ Uploader service ⇢ Image generator: No: retry with new noise 🟡

Failed images are simply regenerated with new random noise, so users only see good ones.

## 7. Interview takeaways

- Contrast tuning-free (one shared model, fast per user) with tuning-based (one finetune per user, better identity).
- Be able to say what each tuning-based method updates: one token, the whole model, or small added matrices.
- DreamBooth needs two tricks: a rare-token identifier and prior preservation loss.
- Measure identity with face recognition, not only CLIP or DINO.
- Extra topics: output diversity after finetuning, multiple sizes and aspect ratios, deepfake risks, handling personal data.
