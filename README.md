# Semantic Search

A lightweight semantic search engine for recruiter-visible demos.

## What It Shows

- Document indexing over structured JSON content
- Query understanding through synonym expansion and semantic token normalization
- Hybrid ranking that mixes semantic and lexical evidence
- Transparent scores for debugging and explainability

## Demo

```bash
python -m semantic_search.cli \
  --data data/documents.json \
  --query "candidate screening workflow for recruiters" \
  --top-k 3
```

## Example Queries

- `vector retrieval for LLM apps`
- `candidate screening workflow for recruiters`
- `monitor financial fraud anomalies`

## Recruiter Angle

This project is useful in interviews because it shows how retrieval quality improves when exact keyword matching is not enough. The architecture is intentionally simple and can be upgraded to dense embeddings or vector databases.

