# Hybrid RAG with re-ranking and evaluation

BM25 + vector search, merged with Reciprocal Rank Fusion, re-ranked, then answered with citations.

## Run
```
pip install -r requirements.txt
python evaluate.py                      # real models (downloads them once)
python rag.py "How many vacation days do I get?"
python rag.py "your question" --docs path/to/folder
python -m unittest test_rag             # no downloads or API key needed
```
Set `ANTHROPIC_API_KEY` for written answers (paid API). Without it you get the retrieved passages.

## Results (all-MiniLM-L6-v2 + ms-marco-MiniLM-L-6-v2)
20 hand-written questions, 16 one-paragraph documents. Latency is from one Windows laptop or PC run.

| method | hit@1 | recall@3 | mrr@5 | ndcg@5 | ms/query |
|---|---|---|---|---|---|
| bm25 | 0.35 | 0.45 | 0.38 | 0.40 | 12.7 |
| vector | 1.00 | 1.00 | 1.00 | 1.00 | 12.1 |
| hybrid | 0.75 | 1.00 | 0.87 | 0.90 | 18.3 |
| re-ranked | 0.95 | 0.95 | 0.96 | 0.97 | 137.8 |

**Vector search alone did best here.** BM25 scored 0.12 MRR on reworded questions, and fusing
those weak rankings with the vector ranking pushed some right answers down (hybrid hit@1 0.75).
Re-ranking recovered most of them but cost about 11 times the latency of vector search and
still missed one ("getting money back for something I bought for work").

Vector search also got every exact code right, so this set gives no evidence that hybrid search
is needed. It is too small and easy to settle that: a larger corpus with many similar codes,
names or part numbers would be a fairer test.

## Interview questions
- **Why hybrid?** BM25 is strong on rare exact terms; embeddings can match different wording.
  On this test set it did not help, so I would keep it only if a harder set showed a gain.
- **Why RRF?** BM25 and cosine scores are on different scales. RRF uses only rank positions.
- **What does the cross-encoder add?** It reads query and passage together, which is more
  precise than comparing two separate vectors, but too slow to run over every chunk.
- **What can't re-ranking fix?** A document that never reached the candidate pool.
- **Why 120-word chunks, 30 overlap?** A starting default, not tuned. These sample documents
  are each shorter than one chunk, so test chunk sizes on longer files.
- **Weaknesses of this evaluation?** Tiny, self-written set; one relevant document per question;
  a pool of 20 covers all 16 documents, so it says nothing about candidate recall at scale.
  It measures retrieval only, not whether the generated answer is faithful.
- **How would you scale it?** A vector database with approximate nearest neighbour search and
  an inverted index for BM25, instead of scoring every chunk in Python.

## Try yourself
1. Add 10 harder questions, including some with no answer in the documents.
2. Index longer files and compare chunk sizes 60, 120 and 250.
3. Add a score threshold so the system can say "not found".
