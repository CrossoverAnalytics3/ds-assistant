---
id: rag_qa
title: Answer questions from your own documents, with citations
stage: 4
category: text
use_when: People ask questions whose answers live in policies, manuals or past tickets, and every answer must point to its source.
entry: rag_qa
inputs:
  - question: the user's question
  - docs: "list of {id, text} chunks (split long documents into passages first)"
  - call_llm: "function (prompt: str) -> str"
  - k: number of chunks to retrieve
  - min_score: retrieval similarity below which the assistant says it can't find an answer
returns: dict with answer, cited_ids, retrieved (id, score), citations_valid, answered
prechecks:
  - documents are current and the user is allowed to see them
requires: [numpy, scikit-learn]
source: [LangChain project]
---
## Read it
Retrieval here is TF-IDF cosine similarity: no embeddings service needed, and it's a fair baseline. Swap in embeddings if questions use different words than the documents. The checks that matter: `citations_valid` (every cited ID was actually retrieved) and `answered` (the model didn't fall back to "not in the documents"). Log both and review a sample of answers weekly.

## Report as
"Answered {answered_share:.0%} of questions from the documents; every answer cites its source passage."

## Common mistakes
- Letting the model answer from general knowledge when retrieval finds nothing.
- Never checking that cited passages exist or support the answer.

## Code
```python
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NOT_FOUND = "NOT_IN_DOCUMENTS"


def rag_qa(question, docs, call_llm, k=3, min_score=0.05):
    vec = TfidfVectorizer(stop_words="english").fit([d["text"] for d in docs] + [question])
    sims = cosine_similarity(vec.transform([question]), vec.transform([d["text"] for d in docs]))[0]
    order = np.argsort(sims)[::-1][:k]
    retrieved = [(docs[i]["id"], float(sims[i])) for i in order if sims[i] >= min_score]
    if not retrieved:
        return {"answer": None, "cited_ids": [], "retrieved": [], "citations_valid": True,
                "answered": False}
    context = "\n\n".join(f"[{docs[i]['id']}] {docs[i]['text']}" for i in order if sims[i] >= min_score)
    prompt = ("Answer the question using only the passages below. Cite passage IDs in square "
              f"brackets after each claim, like [doc1]. If the passages don't answer it, reply "
              f"exactly {NOT_FOUND}.\n\nPassages:\n{context}\n\nQuestion: {question}")
    answer = call_llm(prompt).strip()
    if NOT_FOUND in answer:
        return {"answer": None, "cited_ids": [], "retrieved": retrieved, "citations_valid": True,
                "answered": False}
    ids = {r[0] for r in retrieved}
    cited = sorted(set(re.findall(r"\[([^\[\]]+)\]", answer)))
    return {"answer": answer, "cited_ids": cited, "retrieved": retrieved,
            "citations_valid": bool(cited) and all(c in ids for c in cited), "answered": True}
```
