# Chapter 3, Google Translate

**A translation system uses an encoder-decoder Transformer: the encoder understands the source sentence and the decoder writes it in the target language.**

Running example: translate “Quelle belle journée!” from French to Korean.

## 1. Problem and requirements

- **Scale:** over 130 languages and over a billion users (as of 2024).
- **Input:** text up to about 1,000 words.
- **Source language:** the system must detect it. Users cannot always tell what language a text is in.
- **Training data:** terabytes of general text per language, plus parallel (translation) data.
- **Deployment:** cloud only, an internet connection is required. On-device is out of scope.

## 2. Frame as an ML task

The input is a source sentence plus the desired target language. The output is the translated sentence. This is a sequence-to-sequence (seq2seq) task.

Transformers beat older LSTMs and GRUs on translation, especially on long-range links between words. Any Transformer type can translate, but an encoder-decoder is usually preferred because it separates understanding from writing:

- The **encoder** specializes in understanding the source language and can read the whole sentence in both directions.
- The **decoder** specializes in writing the target sentence one token at a time.

We choose the encoder-decoder Transformer.

## 3. Data

General data is prepared as in Chapter 2. The new piece is translation data: about 300 million sentence pairs, each with a source sentence and its translation.

**Preprocessing the pairs**

- Remove pairs where the source or target is missing.
- Remove noisy pairs: HTML tags, or text in the wrong language.
- Remove duplicate pairs so the model does not overfit.
- Handle named entities (names of people and places) with care, since models often get them wrong.

Some classic steps are skipped on purpose. Modern translation models need stop words, punctuation and word endings to understand grammar and context. Stemming or removing punctuation would throw that information away.

**Tokenization.** One vocabulary must cover many languages, so word-level tokens would be far too large. We use subword tokenization with Byte-Pair Encoding (BPE).

BPE starts from single characters, then repeatedly merges the most frequent pair into a new token. An end-of-word marker \</w> shows where each word stops. Take a corpus where cat appears 5 times, cats 3, dog 6 and dogs 4.

![Diagram: BPE builds tokens by merging the most frequent pair each step (BPE merge steps · 5 merges)](images/chart-3b7c23d0d90f5cae.png)


The merging stops when the vocabulary reaches the target size.

## 4. Model

**Encoder.** Embedding, positional encoding, then a stack of Transformer blocks (self-attention plus feed-forward). With inputs of 1,000 words, standard attention is fast enough.

**Decoder.** Embedding, positional encoding, Transformer blocks, and a prediction head that picks the next token. It writes the output one token at a time, using the encoder’s output and the tokens it already wrote.

![Diagram: The encoder reads the source and the decoder writes the target (encoder-decoder translation · 4 blocks)](images/chart-71085861c5e4392d.png)


Three differences between the two:

| Difference | Encoder | Decoder |
| --- | --- | --- |
| Cross-attention | None | Each target token attends to all encoder outputs, which brings in the source sentence |
| Self-attention | Each token sees every other token | Each token sees only earlier tokens (future ones are masked) |
| Prediction head | None | Turns outputs into next-token probabilities |

### Training in two stages

**1. Pretraining.** Use general multilingual data (C4, Wikipedia, StackExchange). Keep every language we plan to translate and drop the rest. The goal is masked language modeling (MLM): hide some input tokens and predict them. Next-token prediction would let the decoder cheat, since the encoder already sees the whole sentence. In practice, teams reuse public pretrained models such as T5 or BART, which saves a lot of cost.

![Diagram: Masked language modeling: hide tokens, then predict them (masked language modeling · predict hidden tokens)](images/chart-e642b970dc86b702.png)

**2. Supervised finetuning.** Train on the sentence pairs, with cross-entropy loss on the correct next token. Two options:

| Approach | Idea | Trade-off |
| --- | --- | --- |
| Bilingual | One model per language pair | More accurate, more models to run |
| Multilingual | One model for many pairs | Simpler and cheaper to deploy, quality can match or beat bilingual |

This chapter picks bilingual to prioritize accuracy.

### Sampling

Use beam search, a deterministic method. Translation needs consistent, accurate output, not creativity. Stochastic methods (top-k, top-p) fit open-ended writing better.

## 5. Evaluation

Offline metrics compare a model translation (the candidate) with a human reference translation:

| Metric | What it measures | Strength | Weakness |
| --- | --- | --- | --- |
| BLEU | Precision of matching word sequences (n-grams), with a penalty for translations that are too short | Easy and fast | Ignores meaning |
| ROUGE | Recall: how much of the reference is covered | Easy and fast | A good paraphrase can score low |
| METEOR | Precision and recall, and also counts synonyms and word forms | Closer to human judgment | Slower, needs language resources |

Online metrics: user feedback and ratings on translation quality, and engagement as a sign of satisfaction.

## 6. System design

Two components work together:

1. **Language detector.** Finds the source language. It is a sequence classification task, so an encoder-only Transformer fits. Pool the outputs (average them, or use the last token) and send them to a prediction head that outputs a probability for each language.
2. **Translation service.** Takes the detected language and the language the user wants, then picks the matching bilingual model (for example French to Korean) and runs beam search to produce the translation.

![Diagram: A detector finds the source language, then a bilingual model translates (translation system · detector then bilingual model)](images/chart-042aa0f3286f5383.png)


## 7. Interview takeaways

- Pick the encoder-decoder Transformer and say why: it separates understanding from generation.
- Know the encoder-decoder differences: cross-attention, masked self-attention, prediction head.
- Explain BPE and why subwords suit many languages.
- Know MLM for pretraining, and bilingual vs multilingual finetuning.
- Use beam search for consistent output, and compare BLEU, ROUGE and METEOR.
- Add a language detector in front of the translation models.
