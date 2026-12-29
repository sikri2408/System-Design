# GenAI system design: Chapter 4, ChatGPT personal assistant chatbot

28 Dec 2026 · @Gandharv Sikri

**A chatbot is a decoder-only LLM trained in three stages (pretrain, instruction finetune, human-feedback alignment) and wrapped in safety checks.**

Running example: a user asks “Where was Bill Gates born?” and the chatbot answers in plain text.

## 1. Problem and requirements

- **Language:** English first.
- **Safety:** outputs must be safe and unbiased, with strict content moderation.
- **Tasks:** give information and answer questions.
- **Modality:** text in, text out.
- **Memory:** handle follow-up questions inside a session, with a context window of at least 4,096 tokens.
- **Out of scope:** browsing the web, calling APIs, and personalization.
- **Data:** a dataset of about 80,000 instruction and answer pairs is available.

## 2. Frame as an ML task and prepare the data

The input is a text prompt and the output is a text reply, so this is text generation. A language model with billions of parameters is called a large language model (LLM). Like most modern LLMs (GPT, Gemini, Llama), we use a decoder-only Transformer.

Training data comes mostly from crawled web pages, so it needs careful cleaning:

- **Extract content:** parse the HTML and keep the main text. Drop ads, menus and boilerplate.
- **Filter URLs and domains:** block low-quality blogs, content farms and spam. Allow trusted sources.
- **Remove inappropriate content:** use ML models to drop offensive, harmful and NSFW text.
- **Anonymize personal data (PII):** required by privacy laws.
- **Remove low-quality text:** score coherence, relevance, grammar and readability.
- **Deduplicate:** keep one copy of the same article found on many sites.
- **Remove irrelevant text:** odd characters, and languages the bot will not support.
- **Tokenize:** use subword tokenization such as BPE.

## 3. Model

### Positional encoding for long context

A 4,096-token window needs a position method that works over long text.

| Method | Idea | Weakness or strength |
| --- | --- | --- |
| Absolute | Each position has its own vector | Poor at relative distance and at lengths not seen in training |
| Relative | Encode the distance between two tokens, not their positions | Knowing that “car” follows “chased” matters more than their positions 5 and 10 |
| RoPE (rotary) | Rotate each embedding by an angle set by its position | Captures absolute and relative position, generalizes to longer text, a bit more math |

RoPE is the common modern choice.

### Three-stage training

![Diagram: Three stages turn raw text into a helpful, safe assistant (three-stage LLM training · data, stage, model)](images/chart-91d9dcba7de61aae.png)

+ Internet text · Trillions of tokens
+ Demonstrations · 10K to 100K pairs
+ Human rankings · Which answer is better
+ 1\. Pretraining · Next-token prediction
+ 2\. Finetuning (SFT) · Prompt and response pairs
+ 3\. RLHF · Reward model plus PPO
+ Base model · Only continues text
+ SFT model · Answers prompts
+ Aligned model · Helpful and safe
+ Internet text → 1. Pretraining
+ Demonstrations → 2. Finetuning (SFT)
+ Human rankings → 3. RLHF
+ 1\. Pretraining → Base model
+ 2\. Finetuning (SFT) → SFT model
+ 3\. RLHF → Aligned model
+ 1\. Pretraining → 2. Finetuning (SFT)
+ 2\. Finetuning (SFT) → 3. RLHF

**1. Pretraining.** Train on trillions of tokens from the internet to build a base model with broad language and world knowledge. It costs millions of dollars and takes months. Typical sources: Common Crawl, C4, GitHub, Books, Wikipedia, ArXiv and Stack Exchange. Llama 1 used about 1.4 trillion tokens, with Common Crawl at 67%. The goal is next-token prediction with cross-entropy loss.

The result only continues text. Given “I want to learn programming” it keeps writing the sentence instead of answering.

**2. Supervised finetuning (SFT).** Train on demonstration data: pairs of a prompt and a good response. This data is small (10,000 to 100,000 pairs, for example InstructGPT 14,500 and Alpaca 52,000) but high quality, written by educated human contractors or domain experts. The goal and loss stay the same, so the model now answers prompts.

SFT answers are plausible but not always the best. One may be unhelpful, unsafe or rude.

**3. RLHF (reinforcement learning from human feedback).** This is the alignment stage. It teaches the model which plausible answer people prefer. It has two steps:

- **Train a reward model.** It scores a (prompt, response) pair with one number. Usually it is a copy of the SFT model with a new prediction head.
- **Optimize the SFT model.** Use reinforcement learning (PPO) to raise the reward score.

To train the reward model, collect prompts, let the SFT model write several answers, have humans rank them, then build (prompt, winning, losing) pairs. The margin ranking loss is max(0, m minus (score\_win minus score\_lose)): the model is pushed until the winner outscores the loser by at least the margin m.

![Diagram: RLHF loop: score the answers, then nudge the model toward high scores (RLHF optimization loop · 5 steps and an update)](images/chart-d197f79eb6367c8f.png)

+ Prompt · A user question
+ SFT model · Model to improve
+ Answers · Several per prompt
+ Reward model · Scores each answer
+ Score · One number each
+ Update weights · PPO favors high scores
+ The reward model is trained first, from human rankings of answers. Then this loop repeats.
+ Prompt → SFT model
+ SFT model → Answers
+ Answers → Reward model
+ Reward model → Score
+ Score → Update weights
+ Update weights → SFT model

## 4. Sampling

Sampling is how the next token is picked from the model’s probabilities. Chatbots need open-ended, varied text, so stochastic methods fit better than deterministic ones.

| Method | How it picks | Notes |
| --- | --- | --- |
| Greedy search | The single most likely token | Repeats itself, and can miss a better sequence hidden behind a low-probability token |
| Beam search | Keeps the top k sequences at once | Better than greedy, still dull for open-ended chat |
| Multinomial | Random draw from all probabilities | Too random, so text drifts and loses coherence |
| Top-k | Random draw from the k most likely tokens | Fixed k is a problem: too many choices when the model is sure, too few when it is unsure |
| Top-p (nucleus) | Random draw from the smallest set whose probabilities add up past p | Adapts to the situation, and is the usual pick |

Two dials refine any method:

- **Temperature:** divides the raw scores before softmax. Above 1 spreads the probabilities (more random, creative). Below 1 sharpens them (more focused). If the model rambles, temperature is too high. If it repeats, too low.
- **Repetition penalty:** lowers the chance of tokens already used, or stops repeated n-grams.

Typical settings from the book:

| Use case | Temperature | Top-p |
| --- | --- | --- |
| Code generation | 0.2 | 0.1 |
| Chatbot replies | 0.5 | 0.5 |
| Creative writing | 0.7 | 0.8 |

The chatbot uses top-p sampling.

![Chart: Chatbots sample with top-p and a middle temperature (sampling methods and temperature by use case)](images/chart-1e13b26aac1a71b5.png)

+ Deterministic
  + Greedy
  + Beam
+ Stochastic · chatbot pick
  + Multinomial
  + Top-k
  + Top-p
+ Temperature by use case
+ 0.2 · Code
+ 0.5 · Chatbot
+ 0.7 · Creative
+ 0 = focused · 1 = more creative

## 5. Evaluation

Perplexity alone says little about what an LLM can do, so we test it from several sides.

**Offline**

- **Traditional:** perplexity, which measures how well the model predicts real text.
- **Task-specific:** common-sense reasoning (HellaSwag, WinoGrande), world knowledge (TriviaQA, SQuAD), reading comprehension, math (GSM8K, MATH), code generation, and composite benchmarks (MMLU, AGIEval).
- **Safety:** toxicity (RealToxicityPrompts, ToxiGen), bias and fairness, truthfulness (TruthfulQA), privacy leakage, and adversarial robustness (AdvBench).
- **Human evaluation:** people rate helpfulness and safety. It is the most reliable check.

**Online:** user feedback and ratings, engagement (queries per user, session length), conversion rate, and public leaderboards such as Chatbot Arena.

![Diagram: An LLM is tested offline from four sides, then online (LLM evaluation map · offline and online)](images/chart-7dfc1e9534b917e3.png)

+ Offline, before launch
  + Traditional · Perplexity: how well it predicts real text
  + Task-specific · Reasoning, knowledge, reading · Math, code, MMLU, AGIEval
  + Safety · Toxicity, bias, truthfulness · Privacy, adversarial attacks
  + Human evaluation · People rate helpfulness and · safety. Most reliable check.
+ Online, after launch
  + User feedback and ratings
  + Engagement
  + Queries, session length
  + Conversion rate
  + Online leaderboards
  + For example Chatbot Arena

## 6. System design

Besides the model, the chatbot needs an inference pipeline that handles each user message in real time:

1. **Safety filtering.** Checks the prompt for harmful or inappropriate input.
2. **Prompt enhancer.** Cleans up the prompt: fixes errors, removes ambiguity and expands it, for example “Tell me about NYC” becomes a clearer request about its landmarks.
3. **Response generator.** Runs the LLM with top-p sampling. It can write several candidates and pick the best by set criteria.
4. **Response safety evaluator.** Checks the answer before the user sees it. It is the last safeguard.
5. **Rejection response generator.** If the prompt or the answer is unsafe, writes a polite explanation of why it cannot help.
6. **Session management.** Keeps the chat history and feeds it, with the enhanced prompt, into the generator so follow-ups make sense.

![Diagram: Every prompt and every answer passes a safety check (chatbot inference pipeline · two safety gates)](images/chart-9fb4f0a20b1db4ee.png)

+ Prompt · From the user
+ Safety · Check prompt (safety checks)
+ Enhancer · Clean prompt (prompt preparation)
+ Generator · LLM, top-p (the LLM)
+ Safety · Check answer (safety checks)
+ Reply · To the user
+ Session history · Past turns (prompt preparation)
+ Rejection reply · Polite explanation 🟡
+ Prompt → Safety · Check prompt
+ Safety · Check prompt → Enhancer
+ Enhancer → Generator
+ Generator → Safety · Check answer
+ Safety · Check answer → Reply
+ Session history → Generator
+ Safety · Check prompt ⇢ Rejection reply: unsafe prompt 🟡
+ Safety · Check answer ⇢ Rejection reply: unsafe answer 🟡

## 7. Interview takeaways

- Name the three stages and what each adds: knowledge, instruction following, human preference.
- Explain RLHF clearly: reward model first, then PPO to maximize it.
- Prefer top-p with temperature for chat, and say why greedy and multinomial fall short.
- Evaluate on many fronts: tasks, safety, humans, and live metrics.
- Wrap the LLM in input and output safety checks and session management.
- Extra topics: RAG (Chapter 6), long context, multimodal LLMs, distillation, DPO, red-teaming.
