# GenAI system design: Chapter 2, Gmail Smart Compose

28 Dec 2026 · @Gandharv Sikri

**Smart Compose predicts the next few words of an email as you type, using a decoder-only Transformer, and a small set of filters keeps the suggestions short, confident and fair.**

Running example: you type “I hope you” and the system suggests “are doing well!”.

## 1. Problem and requirements

The questions to ask, and the answers the interviewer gives:

- **Context:** use the email body typed so far. Other signals (subject, past emails) can come later.
- **Language:** English first.
- **Fairness:** suggestions must not be biased.
- **Scale:** about 1.8 billion users, up to 500 emails per user per day.
- **Speed:** suggestions must feel instant, around 100 ms.
- **Cost:** it matters, but build the system first and optimize later.

## 2. Frame as an ML task

The input is the words typed so far. The output is the likely next words. That makes it a text generation task.

Two architectures handle sequences: RNNs and Transformers. Transformers win for two reasons:

- **Parallelism:** an RNN reads one step after another. A Transformer reads all tokens at once with self-attention.
- **Long sequences:** attention can focus on any word, however far back. RNNs forget distant words (the vanishing gradient problem).

So we choose a Transformer.

## 3. Data

Two data sources: general text (books, websites, social media) to learn language, and email text to learn the task. Raw text is noisy and models need numbers, so two steps follow.

**Step 1: clean and normalize**

- Remove non-English text.
- Remove confidential data: replace names, URLs, emails and phone numbers with placeholders such as ###@gmail.com.
- Remove odd symbols and emojis, and remove duplicates so the model is not biased.
- Normalize formats: (123) 456-7890 and 123.456.7890 both become 1234567890.

![Diagram: Raw text becomes token IDs in four steps (text preparation steps)](images/chart-e8c63d826b945ec1.png)

+ Raw text · books, web, emails (Input)
+ Clean · English only, dedupe, hide private data (Cleanup)
+ Normalize · one format for phones (Cleanup)
+ Subword tokens, IDs · BPE or SentencePiece model-ready numbers (Model input)
+ Raw text → Clean
+ Clean → Normalize
+ Normalize → Subword tokens, IDs

**Step 2: tokenize and index.** Split text into tokens, then replace each token with its ID number.

|  | Character-level | Word-level | Subword-level |
| --- | --- | --- | --- |
| Token | One character | One word | Part of a word |
| Vocabulary size | 100 to 1,000 | 300,000+ | 50,000 to 150,000 |
| Unseen words | Handled | Cannot handle | Split into known subwords |
| Quality | Poor | Good but costly | Good and practical |

Smart Compose uses subword tokenization such as Byte-Pair Encoding (BPE) or SentencePiece. It keeps the vocabulary manageable and still handles new words.

## 4. Model

Transformers come in three kinds. Smart Compose needs one that generates text, so it uses a decoder-only Transformer.

| Kind | Best for | Examples |
| --- | --- | --- |
| Encoder-only | Understanding text: sentiment, classification | BERT |
| Decoder-only | Generating text one token at a time | GPT-4, Llama, Gemini |
| Encoder-decoder | Turning one text into another, like translation | Used in Chapter 3 |

A decoder-only Transformer has four parts:

1. **Text embedding.** Turns each token ID into a dense vector. Similar words, like happy and joyful, end up close together.
2. **Positional encoding.** Attention ignores word order, so this adds each token’s position. It can be fixed (sine and cosine, no extra parameters) or learned (best fit, but more parameters).
3. **Transformer blocks.** A stack of blocks, each with multi-head attention and a feed-forward layer.
4. **Prediction head.** Gives a probability for every token in the vocabulary. The top one is the next word.

![Diagram: A decoder-only Transformer predicts one token, then repeats (decoder-only Transformer · one token per pass)](images/chart-e478152a424483ab.png)

+ Tokens in · I hope you
+ Embedding · Plus position
+ Transformer · Stack of blocks
+ Output head · Odds per token
+ Next token (highlighted) · are
+ Tokens in → Embedding
+ Embedding → Transformer
+ Transformer → Output head
+ Output head → Next token
+ Next token → Tokens in: Add the new token to the input and repeat until the end token

The model repeats this loop for every new token of the suggestion.

### Training in two stages

- **Pretraining:** train on huge general data (such as Common Crawl) to learn the structure of language.
- **Finetuning:** continue on about one billion emails so the model learns email style.

![Diagram: Two-stage training: language first, then the email task (two-stage training · general data then email data)](images/chart-0bc959533a3aa1f8.png)

+ General data · Books, web pages
+ 1\. Pretrain · Learn language
+ 2\. Finetune · Learn email style
+ Email data · About 1B emails
+ Smart Compose (highlighted) · Ready model
+ Same goal in both stages: predict the next token
+ General data → 1. Pretrain
+ 1\. Pretrain → 2. Finetune
+ 2\. Finetune → Smart Compose
+ Email data → 2. Finetune

Both stages use the same goal, next-token prediction, with cross-entropy loss: the loss is low when the model gives high probability to the true next token. Benefits: one base model serves many tasks, it generalizes better, and finetuning is fast.

To give the model more context (subject, sender, earlier emails), combine them into one text prompt. The architecture stays the same.

### Sampling: how the next word is chosen

The model generates one token at a time, feeding each choice back in until it outputs the end token.

| Method | How it works | Result |
| --- | --- | --- |
| Greedy search | Always take the most likely token | Same output every time, but can repeat itself |
| Beam search | Keep the top 3 (beam width) sequences at each step | Consistent, better than greedy |
| Stochastic sampling | Pick randomly using the probabilities | Varied, but unpredictable |

![Diagram: Three ways to pick the next token (sampling methods compared)](images/chart-d022d747dbc5833a.png)

+ Greedy · Keep 1 path · always the top token · Same output each time · can repeat itself
+ Beam search (chosen) · Keep top 3 paths · at every step · Steady and better · than greedy
+ Stochastic · Pick by probability · random draw · Varied output · but unpredictable
+ Users want steady, safe suggestions, so Smart Compose picks the deterministic option.

Smart Compose uses a deterministic method (beam search) because users expect steady, safe suggestions.

## 5. Evaluation

**Offline** (historical emails, before launch):

- **Perplexity:** how well the model predicts the real text. Lower is better.
- **ExactMatch@N:** the share of suggestions whose first N words match what the user really wrote. Three suggestions with two matches give ExactMatch@3 = 2/3.

**Online** (real users):

| Group | Metric | What it tells you |
| --- | --- | --- |
| Engagement | Acceptance rate, usage rate | Are suggestions useful and trusted? |
| Effectiveness | Average completion time | Does it speed up writing? |
| Latency | System response time | Does it appear before the user types it? |
| Quality | Feedback rate, human evaluation | Is quality good enough? |

## 6. System design

The model sits in a small pipeline of services.

1. **Triggering service.** Watches keystrokes and decides when to suggest. Typing “I” is too little context. Typing “I hope” triggers it. This stops suggestions from being too frequent.
2. **Phrase generator.** Runs the model with beam search and returns the top-k completions, each with a confidence score.
3. **Post-processing service.** Cleans the list:
   - Drop long suggestions, which are too specific to match what the user intends.
   - Drop low-confidence suggestions below a threshold.
   - Remove bias: swap gender-specific words for neutral ones (policeman becomes police officer) and replace sensitive terms.
   - Filter NSFW content with word lists and patterns.
4. **Display.** The best remaining suggestion appears in the email.

![Diagram: Post-processing keeps only short, confident, fair suggestions (post-processing filters)](images/chart-5ecd20a11c3b0909.png)

+ Top-k phrases · with confidence
+ Length · not too long (Quality filters)
+ Confidence · above threshold (Quality filters)
+ Bias · neutral wording (Fairness and safety)
+ NSFW filter · words and patterns (Fairness and safety)
+ Too long or unsure: dropped 🟡
+ Top-k phrases → Length
+ Length → Confidence
+ Confidence → Bias
+ Bias → NSFW filter
+ Length ⇢ Too long or unsure: dropped 🟡

![Diagram: Suggestions pass three services before the user sees them (Smart Compose pipeline · 5 stages)](images/chart-964e9ee692ee77e4.png)

+ User types · Partial email
+ Triggering · Enough text?
+ Generator · Beam search
+ Post-process · Filter and fix · Drops long, unsure, biased and NSFW text
+ Display (highlighted) · Top suggestion
+ Trained model
+ User types → Triggering
+ Triggering → Generator
+ Generator → Post-process
+ Post-process → Display
+ Trained model → Generator

## 7. Interview takeaways

- Explain why a decoder-only Transformer fits generation, and why subword tokens are the standard choice.
- Know the two-stage training: pretrain on general text, finetune on emails.
- Choose deterministic decoding for predictable suggestions.
- Wrap the model in a triggering service and a post-processing service for speed, quality and fairness.
- Extra topics for senior roles: multiple languages, personalization, more context, MLM-style objectives.
