from __future__ import annotations

import unittest
from pathlib import Path

from semantic_search.index import SemanticSearchIndex, load_documents


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "documents.json"


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index = SemanticSearchIndex(load_documents(str(DATA_PATH)))

    def test_recruitment_query_ranks_recruitment_doc_first(self) -> None:
        results = self.index.search("candidate screening workflow for recruiters", top_k=3)
        self.assertEqual(results[0].doc_id, "recruitment-analytics")

    def test_llm_query_ranks_rag_doc_first(self) -> None:
        results = self.index.search("vector retrieval for llm apps", top_k=3)
        self.assertEqual(results[0].doc_id, "rag-infrastructure")


if __name__ == "__main__":
    unittest.main()

