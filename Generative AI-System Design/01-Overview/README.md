# GenAI system design: Chapter 1 overview

28 Dec 2026 · @Gandharv Sikri

**GenAI creates new content, and a 7-step checklist helps you design any GenAI system in an interview.** This chapter explains what GenAI is, why it got strong, and the checklist the rest of the book follows.

## Running example

An email summarizer: it turns a long email into two lines. We use it to show what each step of the checklist means.

## 1. What GenAI is

A discriminative model picks a label or number. A generative model creates new content like text, images, audio or video.

|  | Discriminative | Generative |
| --- | --- | --- |
| Learns | P(Y\|X): the boundary between classes | P(X): the data distribution |
| Output | A label or a number | New content |
| Examples | Fraud detection, recommendations | Chatbots, text-to-image, summarization |
| Algorithms | Logistic regression, SVM, trees | Classical: Naive Bayes, GMM. Modern: Transformers, diffusion, GANs, VAEs |

GenAI got strong for three reasons:

- **Data:** it learns from unlabeled internet data (self-supervised learning), so nobody has to label it.
- **Model size:** more parameters (the learned numbers) and more FLOPs (math per run) let it learn richer patterns.
- **Compute:** GPUs and TPUs, plus training spread across many machines, make huge models possible.

![Diagram: Three ingredients make GenAI strong (why GenAI got strong)](images/chart-612716531eb7b7c3.png)

+ Data · unlabeled, self-supervised
+ Model size · more parameters and FLOPs
+ Compute · GPUs, TPUs, many machines
+ Scaling law: grow all three together and quality improves steadily
+ Data — Model size
+ Model size — Compute

Scaling law: a bigger model, more data and more compute improve results in a steady, predictable way.

Main risks: bias, misinformation, high energy use, hallucination (confident wrong answers) and deepfakes.

## 2. The 7-step checklist

Work through these seven steps in order. Here is what each one means for the email summarizer.

![Diagram: Seven steps take you from a vague prompt to a running system (7-step design checklist · 7 steps in order)](images/chart-80baa2d63e421ec1.png)

+ 1\. Clarify · Ask what to build
+ 2\. Frame · Pick the ML task
+ 3\. Data · Collect and clean
+ 4\. Model · Train and sample
+ 5\. Evaluate · Offline and online
+ 6\. System · Add safety, feedback
+ 7\. Deploy · Run and monitor
+ 1\. Clarify → 2. Frame
+ 2\. Frame → 3. Data
+ 3\. Data → 4. Model
+ 4\. Model → 5. Evaluate
+ 5\. Evaluate → 6. System
+ 6\. System → 7. Deploy

The first four steps build the model; the last three prove it works and ship it.

1. **Clarify requirements.** Ask what the system must do: short or detailed summaries? Which languages? Phone or cloud? How many users?
2. **Frame as an ML task.** The input is email text and the output is text, so this is text generation.
3. **Prepare data.** Collect the data, then clean it (see Data below).
4. **Develop the model.** Pick an architecture, train it, then choose how it picks words (see Model below).
5. **Evaluate.** Test offline before launch and online after.
6. **Design the whole system.** The model is one part of a bigger system. Add safety filters, post-processing and a feedback loop.
7. **Deploy and monitor.** Run it in production and watch for failures. The book covers this step only lightly.

## 3. Data

Internet data is messy, so it must be cleaned before training. Clean data is deduplicated, free of harmful content and ranked by quality.

![Diagram: Raw data becomes training data in three cleaning passes (data cleaning flow · 3 passes)](images/chart-05ed64554cb75936.png)

+ Raw data · Web, books, code
+ Deduplicate · Remove repeats
+ Filter · Harm, NSFW, junk
+ Score quality · Keep the best
+ Clean data (highlighted) · Diverse and balanced
+ Raw data → Deduplicate
+ Deduplicate → Filter
+ Filter → Score quality
+ Score quality → Clean data

- **Dedupe and balance:** repeated text biases the model, so remove it and keep the data diverse.
- **Synthetic data:** AI-written data adds variety and scale, but the generating model’s mistakes can spread.
- **Check early:** look for bias and for private or sensitive data before training.

## 4. Model

The Transformer is the architecture behind most GenAI models. Its key idea is self-attention: each word looks at every other word and decides how much each one matters.

![Diagram: Self-attention lets one word weigh every other word (self-attention · one word looking at four others)](images/chart-b9b7fc99ecb0da97.png)

+ Query word: sat (highlighted)
+ the \[1\]
+ cat
+ sat
+ on
+ the \[2\]
+ Line thickness = how much attention each word gets
+ Query word: sat — the \[1\], cat, on, the \[2\]

```latex
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^{T}}{\sqrt{d_k}}\right)V
```

- **Q (query):** what this word is looking for.
- **K (key):** what each word offers.
- **V (value):** the content passed along.
- **Softmax:** turns the scores into weights that add up to 1.

Multi-head attention runs several of these in parallel, so each head can pick up a different pattern.

Training usually has three stages: pretrain on huge data, finetune for the task, then align with human values. An LLM’s training goal is to predict the next word.

![Diagram: Three training stages build up the model (three training stages)](images/chart-01114a3b4474c0c6.png)

*The text below describes the image above and may be incomplete or inexact.*

+ 1\. Pretrain · predict next word, huge data
+ 2\. Finetune · teach one task
+ 3\. Align · match human values
+ Example: the email summarizer is finetuned on email and summary pairs.
+ 1\. Pretrain → 2. Finetune
+ 2\. Finetune → 3. Align

Sampling is how the model picks the next word: greedy, beam search, top-k or top-p. Beam search gives steady text with less variety.

## 5. Training big models

Three tricks make big training fit:

- **Gradient checkpointing:** save fewer intermediate results and recompute them when needed. This saves memory.
- **Mixed precision:** use smaller numbers where safe. This runs faster.
- **Distributed training:** split the work across GPUs, in one of three ways.

Use data parallelism when the model fits on one GPU. Use pipeline parallelism for very deep models. Use tensor parallelism when a single layer is too big.

![Diagram: Three ways to split training across GPUs (distributed training · 3 ways to split the work)](images/chart-dca527f1f338763a.png)

+ Data parallel · Split the data
+ GPU 1: full model (Data parallel)
+ GPU 2: full model (Data parallel)
+ GPU 3: full model (Data parallel)
+ Pipeline parallel · Split the layers
+ GPU 1: layers 1-4 (Pipeline parallel)
+ GPU 2: layers 5-8 (Pipeline parallel)
+ GPU 3: layers 9-12 (Pipeline parallel)
+ Tensor parallel · Split inside one layer
+ GPU 1: left half (Tensor parallel)
+ GPU 2: right half · Halves are combined after (Tensor parallel)
+ GPU 1: layers 1-4 → GPU 2: layers 5-8
+ GPU 2: layers 5-8 → GPU 3: layers 9-12

## 6. Evaluate

Test offline before launch and online after. For generated content, check both quality and whether it matches the request: a text-to-image model must look good and match the prompt.

| Type | Used for | Example metrics |
| --- | --- | --- |
| Offline (before launch) | Classification | Precision, recall, F1 |
| Offline | Text generation | Perplexity, ROUGE |
| Offline | Image or video | FID, FVD |
| Online (after launch) | Real users | CTR, latency, retention, satisfaction |

![Diagram: Offline checks come before launch, online checks after (offline vs online evaluation)](images/chart-a4aec350c1f71ccb.png)

+ Trained model · candidate
+ Offline evaluation · F1, ROUGE, FID, FVD
+ Online evaluation · CTR, retention, feedback
+ real-user results feed the next version
+ Trained model → Offline evaluation
+ Offline evaluation → Online evaluation
+ Online evaluation → Trained model

## 7. Interview takeaways

- Walk the 7 steps in order, and name trade-offs at each one.
- In step 6, always mention safety filters, bias, scale and a feedback loop.
- Be ready to explain data cleaning, training stages, sampling and metrics.
- A single model is rarely the whole answer. The system around it matters.
