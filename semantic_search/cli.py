"""CLI for semantic search."""

from __future__ import annotations

import argparse
import json

from .index import SemanticSearchIndex, load_documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a semantic search query over JSON documents.")
    parser.add_argument("--data", required=True, help="Path to the JSON document collection.")
    parser.add_argument("--query", required=True, help="User query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of formatted text.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    documents = load_documents(args.data)
    index = SemanticSearchIndex(documents)
    results = index.search(args.query, top_k=args.top_k)

    if args.json:
        payload = [result.__dict__ for result in results]
        print(json.dumps(payload, indent=2))
        return

    print(f"Semantic search results for: {args.query}")
    print("=" * (len(args.query) + 29))
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result.title} [{result.score:.3f}]")
        print(f"   semantic={result.semantic_score:.3f} lexical={result.lexical_score:.3f}")
        print(f"   {result.snippet}")


if __name__ == "__main__":
    main()

