# GenAI system design: Chapter 6, Retrieval-Augmented Generation (RAG)

28 Dec 2026 · @Gandharv Sikri

**RAG lets a general LLM answer from your own documents: find the right chunks first, then write the answer from them.**

Running example: an employee asks a company chatbot, “How do I submit an expense report?”

## 1. Problem and requirements

We build a ChatPDF-style bot that answers employee questions from internal company documents. Perplexity.ai is a real example: it searches outside sources, then writes an answer with citations.

| Topic | Requirement |
| --- | --- |
| Knowledge base | Wiki pages plus an internal “Stack Overflow”; about 5 million pages |
| Change rate | Documents change slowly; the base grows about 20% a year |
| References | Every answer must cite its source documents |
| Latency | A few seconds is fine |
| Language | English only |
| Follow-ups and feedback | Not in version 1, but the design must allow them later |
| Safety | Light attention; focus on architecture and performance |

## 2. Frame it: finetune, prompt, or RAG

A general LLM does not know your company’s documents. There are three ways to teach it.

| Approach | Idea | Good | Bad |
| --- | --- | --- | --- |
| Finetuning | Retrain the LLM on company data | Tailored tone and domain skill | Costly; cannot point to source documents; stale when docs change |
| Prompt engineering | Paste the documents into the prompt | Easy and cheap; no retraining | 5M pages never fit the context window; answers vary with wording |
| RAG | Retrieve the few relevant chunks, then let the LLM answer from them | Scales to large, changing data; can cite sources | More parts to build and tune |

**Choice: RAG.** It has two parts: retrieval finds the most relevant chunks for the query, and generation has an LLM write the answer from the query plus those chunks.

Running example: for the expense question, retrieval pulls the expense-policy chunk; the LLM turns it into a short answer with a link to the policy page.

![Diagram: RAG finds the right chunks first, then the LLM answers from them (RAG flow · retrieve, then generate)](images/chart-aefba17d5e438685.png)

+ User query · expense question
+ Retriever · embed + search (Retrieval)
+ Top chunks · policy page text (Retrieval)
+ LLM · writes the answer (Generation)
+ Vector index · 40M chunks (Data store)
+ Answer + sources · cites the policy (Final output)
+ User query → Retriever
+ Retriever → Top chunks
+ Top chunks → LLM
+ User query → LLM: the query goes to the LLM too
+ Vector index → Retriever: nearest chunks
+ LLM → Answer + sources: writes from chunks only

The retriever searches the vector index; the LLM sees only the retrieved chunks plus the query, so its answer can be traced back to documents.

## 3. Data preparation: parse, chunk, index

RAG quality depends on how well the knowledge base is prepared. Three steps turn PDFs into searchable vectors.

1. **Parse.** Pull text, tables and images out of each PDF page. Rule-based parsers are simple but break on unusual layouts. AI-based parsers use layout detection plus OCR (reading text from images), so they cope with varied layouts but run slower. Cloud services such as Google Document AI do this for you.
2. **Chunk.** Cut long text into small pieces. One vector for a whole book blurs the details, and the book would not fit the LLM’s input limit anyway. Common ways to cut: by length with overlap, by sentence using regular expressions, or by headers for HTML and Markdown.
3. **Index.** Turn each chunk into an embedding (a list of numbers that captures meaning) and store it in a searchable table.

**How big is the index?** Assume each page has about 1,500 characters and 3 images. With 500-character chunks and 200 overlap, a page gives 5 text chunks plus 3 image chunks.

```latex
5M \times \left(\frac{1500}{500-200} + 3\right) = 40M \text{ chunks}
```

That is about 40 million chunks, growing 20% a year. Keyword search and full-text search are slow at this scale and miss synonyms. Knowledge graphs are costly to build. **Vector search** understands meaning and scales, so we choose it.

![Diagram: PDFs become overlapping chunks, then vectors in an index (data preparation · parse, chunk, embed, index)](images/chart-ac0854cdd2a68f2e.png)

*The text below describes the image above and may be incomplete or inexact.*

+ PDF pages · 5M pages
+ 1 Parse · layout + OCR
+ 2 Chunk · small pieces
+ 3 Embed · CLIP vectors
+ Index · vector table
+ Chunking: 500-character pieces that overlap by 200
+ one page: about 1,500 characters
+ chunk 1
+ chunk 3
+ chunk 5
+ chunk 2
+ chunk 4
+ Neighbors repeat 200 characters, so a sentence cut at one edge appears whole in the next chunk.
+ One page gives 5 text chunks plus 3 image chunks.
+ PDF pages → 1 Parse
+ 1 Parse → 2 Chunk
+ 2 Chunk → 3 Embed
+ 3 Embed → Index

Each step turns messy PDFs into small, searchable vectors; overlap keeps ideas from being cut in half.

## 4. Model: encoders and retrieval

Three models work together: a text encoder, an image encoder, and the LLM.

- **Text encoder.** An encoder-only Transformer (as in Chapter 3) that turns each text chunk into an embedding.
- **Image encoder.** A CNN or Vision Transformer (as in Chapter 5). Image embeddings must line up with text embeddings, so a text query such as “cats in the office” can find a photo.
- **Two ways to align them.** Use CLIP, which maps text and images into one shared space. Or caption each image and index the caption text. We use a pretrained CLIP for both.
- **Query time.** Embed the query with the same text encoder, then find the nearest chunk embeddings.

**Nearest neighbor search.** Exact search compares the query with all 40M vectors, which costs N × D per query (N items, D dimensions) and is too slow. Approximate nearest neighbor (ANN) trades a little accuracy for big speed:

| ANN family | How it speeds things up |
| --- | --- |
| Tree-based (k-d tree, Annoy) | Split space into regions; search only the relevant ones |
| Hashing (LSH) | Hash close points into the same bucket; search one bucket |
| Clustering-based | Compare to cluster centers first, then search inside the nearest clusters |

We use clustering-based ANN, often through a library such as FAISS.

![Diagram: Clustering-based search skips most of the index (approximate nearest neighbor · clustering-based)](images/chart-679f5f8e871cd9a3.png)

*The text below describes the image above and may be incomplete or inexact.*

+ How the search narrows
+ 1\. Compare the query with every cluster center
+ 2\. Keep the closest
+ cluster (or two)
+ 3\. Search only inside
+ the kept clusters
+ Exact search would scan all 40M vectors instead.
+ Searched cluster · Skipped clusters · Query

The query is compared with a few cluster centers, then with the vectors of the nearest cluster only.

**Optional: RAFT.** If retrieval is good but answers are still poor, finetune the LLM with Retrieval-Augmented Fine-Tuning. Retrieved documents are labeled relevant (golden) or irrelevant (distractor), and the model learns to rely on the golden ones.

## 5. Generation and prompt engineering

The LLM gets the user query plus retrieved chunks, then samples a reply with top-p sampling. A good prompt makes the reply more reliable.

- **Start simple, then iterate.** Use clear action verbs, be specific about format and style, and keep the prompt as short as it can be.
- **Break big tasks into steps.** Smaller subtasks give better results.
- **Chain-of-thought (CoT).** Ask the model to reason step by step before answering. Spending more compute at answer time is called test-time scaling.
- **Few-shot.** Show two or three example question-answer pairs first, so the model copies the format and tone.
- **Role prompting.** Tell the model to act as, say, a helpful internal-support assistant.
- **User context.** Add the user’s language, location and date when relevant.

For our bot, the final prompt says: answer only from the given search results, cite the source for each claim, and say “I don’t know” if the context is empty or unhelpful.

## 6. Evaluation

Judge retrieval and generation separately, so you know which half is broken. Four checks:

| Check | Question it answers | How to measure |
| --- | --- | --- |
| Context relevance | Did retrieval put the right chunks at the top? | Hit rate, MRR, NDCG, Precision@k |
| Faithfulness | Does the answer stick to the retrieved text, with no made-up facts? | Human review; automated fact-checking tools |
| Answer relevance | Does the answer address the question asked? | Human or LLM judge |
| Answer correctness | Does it match the reference answer? | BLEU, ROUGE, METEOR |

Example: the context says Marie Curie won Nobel Prizes in Physics and Chemistry. “Only Physics” is unfaithful. A vague “a healthy diet is important” answers the wrong thing, so relevance is low.

![Diagram: Four checks, four different failure points (RAG evaluation · four checks)](images/chart-975e20982d3b3a80.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Query · what the user asked
+ Retrieved chunks · what search found
+ Generated answer · what the LLM wrote
+ Reference · gold answer
+ Answer correctness
+ matches the reference?
+ Retrieval check · Generation check · End-to-end check · Needs a reference answer
+ Query — Retrieved chunks: Context relevance · right chunks on top? (Retrieval check)
+ Query — Generated answer: Answer relevance · addresses the question? (End-to-end check)
+ Retrieved chunks — Generated answer: Faithfulness · sticks to the chunks? (Generation check)
+ Generated answer — Reference (Needs a reference answer)

Each line compares two things, so a low score points at the retriever, the LLM, or the final answer.

## 7. System design and interview takeaways

At query time the system runs these steps:

1. **Safety filter.** Block harmful or inappropriate queries.
2. **Query expansion.** Fix typos and rephrase so retrieval finds more.
3. **Retrieval.** Embed the query with CLIP, then run ANN search over the index.
4. **Generation.** Build the prompt with CoT, then the LLM writes the answer with top-p sampling.

Indexing runs offline: parse, chunk, embed, store.

![Diagram: Indexing runs offline; each question passes four online stages (RAG system design · offline index, online query)](images/chart-85326e882e2e5977.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Offline: build the index
  + Company docs · wiki + Q&A site
  + Parse + chunk · layout, OCR, overlap
  + Embed · CLIP text + image
  + Vector index · 40M chunks
+ Online: answer one question
  + Query · employee
  + Safety · block unsafe
  + Expansion · rephrase
  + Retrieval · CLIP + ANN
  + Generation · CoT + top-p
  + Answer · with sources
+ unsafe: refuse
+ Data store · Generation · Safety gate · Final output
+ Company docs → Parse + chunk
+ Parse + chunk → Embed
+ Embed → Vector index
+ Vector index → Retrieval: searched at query time
+ Query → Safety
+ Safety → Expansion
+ Expansion → Retrieval
+ Retrieval → Generation
+ Generation → Answer
+ Safety → unsafe: refuse: Retrieval

The offline lane fills the index; the online lane reads from it for every question.

**Interview takeaways**

- Pick RAG over finetuning when data is large, changing, and answers need citations.
- Chunking and parsing quality limit everything downstream.
- Use ANN, not exact search, once you reach millions of vectors.
- Evaluate retrieval and generation separately.
- Extra topics if time allows: table detection in parsing, dynamic retrieval, query rewriting, user-uploaded files, test-time scaling.
