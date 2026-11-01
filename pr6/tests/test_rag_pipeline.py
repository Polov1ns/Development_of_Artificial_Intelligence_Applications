import unittest
from unittest.mock import patch

import numpy as np

from app import documents, embeddings, llm, rag, retrieval
from app.documents import Chunk
from app.index import Hit, SearchIndex


class ChunkingTests(unittest.TestCase):
    def test_long_section_respects_size_and_overlap(self) -> None:
        with patch.object(documents, "CHUNK_SIZE", 12), patch.object(documents, "CHUNK_OVERLAP", 4):
            chunks = documents._split_section("0123456789abcdefghij")

        self.assertEqual(chunks[0][-4:], chunks[1][:4])
        self.assertTrue(all(len(chunk) <= 12 for chunk in chunks))

    def test_invalid_chunk_configuration_is_reported(self) -> None:
        with patch.object(documents, "CHUNK_SIZE", 10), patch.object(documents, "CHUNK_OVERLAP", 10):
            with self.assertRaises(ValueError):
                documents._split_section("A long section.")


class ContextTests(unittest.TestCase):
    def test_context_skips_oversized_hit_and_numbers_included_sources(self) -> None:
        oversized = Hit(Chunk(text="x" * 300, source="large.md"), score=0.9)
        small = Hit(
            Chunk(
                text="A small fact.",
                source="small.md",
                metadata={"title": "Small document", "heading": "Facts", "updated": "2026-01-01"},
            ),
            score=0.8,
        )
        small_context, _ = retrieval.build_context([small])
        budget = retrieval.estimate_tokens(small_context)

        context, sources = retrieval.build_context([oversized, small], budget=budget)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].ref, 1)
        self.assertIn("[1] Small document", context)
        self.assertNotIn("large.md", context)
        self.assertLessEqual(retrieval.estimate_tokens(context), budget)

    def test_context_budget_must_be_positive(self) -> None:
        hit = Hit(Chunk(text="Fact", source="facts.md"), score=0.8)
        with self.assertRaises(retrieval.ContextBudgetError):
            retrieval.build_context([hit], budget=0)


class RetrievalSafetyTests(unittest.TestCase):
    def test_user_filter_cannot_include_internal_documents(self) -> None:
        customer_chunk = Chunk("Customer information", "public.md", {"audience": "клієнт"})
        internal_chunk = Chunk("Staff information", "internal.md", {"audience": "персонал"})
        hits = [Hit(customer_chunk, 0.9), Hit(internal_chunk, 0.8)]
        index = SearchIndex(
            [customer_chunk, internal_chunk],
            np.zeros((2, 2), dtype=np.float32),
            "test",
        )

        with (
            patch.object(embeddings, "embed_query", return_value=np.zeros(2, dtype=np.float32)),
            patch.object(retrieval, "search", return_value=hits) as search,
        ):
            selected = retrieval.retrieve(
                "питання",
                index,
                None,
                filters={"audience": "персонал"},
            )

        self.assertEqual([hit.chunk.source for hit in selected], ["public.md"])
        self.assertEqual(search.call_args.kwargs["filters"], {})


class AnswerValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunk = Chunk(
            text="Повернення можливе протягом 14 днів.",
            source="returns.md",
            metadata={"title": "Повернення", "heading": "Строки", "updated": "2026-01-01"},
        )
        self.hit = Hit(self.chunk, 0.9)
        self.index = SearchIndex([self.chunk], np.zeros((1, 2), dtype=np.float32), "test")

    def answer_with(self, result: dict) -> rag.Answer:
        with (
            patch.object(retrieval, "retrieve", return_value=[self.hit]),
            patch.object(llm, "ask", return_value={
                "result": result,
                "elapsed": 0.1,
                "model": "test",
                "usage": {},
            }),
        ):
            return rag.answer("Коли можна повернути товар?", self.index, None)

    def test_valid_answer_keeps_only_the_source_the_model_cited(self) -> None:
        result = self.answer_with({
            "answer": "Протягом 14 днів [1].",
            "sources": [1],
            "found": True,
        })

        self.assertTrue(result.found)
        self.assertEqual([source.ref for source in result.sources], [1])
        self.assertEqual([hit.chunk.source for hit in result.retrieved], ["returns.md"])

    def test_diagnostics_contain_only_chunks_in_the_model_context(self) -> None:
        skipped_hit = Hit(Chunk("Oversized content", "skipped.md"), 0.95)
        included_source = retrieval.Source(1, self.chunk, self.hit.score)
        with (
            patch.object(retrieval, "retrieve", return_value=[skipped_hit, self.hit]),
            patch.object(retrieval, "build_context", return_value=("[1] returns.md", [included_source])),
            patch.object(llm, "ask", return_value={
                "result": {"answer": "Протягом 14 днів [1].", "sources": [1], "found": True},
                "elapsed": 0.1,
                "model": "test",
                "usage": {},
            }),
        ):
            result = rag.answer("Коли можна повернути товар?", self.index, None)

        self.assertEqual([hit.chunk.source for hit in result.retrieved], ["returns.md"])

    def test_unknown_text_citation_rejects_answer(self) -> None:
        result = self.answer_with({
            "answer": "Протягом 14 днів [9].",
            "sources": [1],
            "found": True,
        })

        self.assertFalse(result.found)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.text, rag.NO_ANSWER)

    def test_found_false_cannot_return_an_unverified_answer(self) -> None:
        result = self.answer_with({
            "answer": "Протягом 14 днів [1].",
            "sources": [1],
            "found": False,
        })

        self.assertFalse(result.found)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.text, rag.NO_ANSWER)


class SchemaTests(unittest.TestCase):
    def test_rejects_blank_answer_and_nonpositive_source_refs(self) -> None:
        from app.schema import validate

        with self.assertRaises(ValueError):
            validate('{"answer":"  ","sources":[],"found":false}')
        with self.assertRaises(ValueError):
            validate('{"answer":"Answer","sources":[0],"found":true}')


if __name__ == "__main__":
    unittest.main()
