"""
Lightweight unit tests for deduplication, final top_k enforcement,
context/request token budgeting, history trimming, single-pass streaming,
and graceful Groq 413/429 handling.

Run without network or vector-DB startup:
    python -m unittest tests/test_rag_budgeting.py
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from config.settings import settings
from pipeline.rag_chain import (
    RAGPipeline,
    _format_llm_error,
    calculate_request_budget,
    select_chunks_within_budget,
    trim_chat_history,
)
from prompts.templates import format_context
from retrieval.hybrid_retriever import HybridRetriever, deduplicate_and_limit
from retrieval.searcher import SearchResult
from utils.helpers import count_tokens


def _make_chunk(
    idx: int,
    score: float = 0.8,
    words: int = 80,
    chunk_id: str | None = None,
    source_url: str = "https://docs.python.org/3/library/asyncio.html",
    expanded: bool = False,
    text: str | None = None,
) -> SearchResult:
    body = text if text is not None else " ".join(f"word{idx}_{i}" for i in range(words))
    meta = {"_expanded": True} if expanded else {}
    return SearchResult(
        text=body,
        score=score,
        source_url=source_url,
        chunk_id=chunk_id if chunk_id is not None else f"chunk-{idx}",
        chunk_index=idx,
        library="python",
        heading=f"Section {idx}",
        metadata=meta,
    )


class TestDeduplicationAndTopK(unittest.TestCase):
    def test_deduplicate_and_limit_enforces_top_k_and_prefers_higher_score(self) -> None:
        chunks = [
            _make_chunk(1, score=0.70, chunk_id="dup-1"),
            _make_chunk(1, score=0.95, chunk_id="dup-1"),
            _make_chunk(2, score=0.90, chunk_id="c2", expanded=True),
            _make_chunk(3, score=0.90, chunk_id="c3", expanded=False),
        ] + [_make_chunk(i, score=0.50 + i * 0.01, chunk_id=f"c{i}") for i in range(4, 25)]

        result = deduplicate_and_limit(chunks, k=8)

        self.assertEqual(len(result), 8)
        self.assertEqual(result[0].chunk_id, "dup-1")
        self.assertEqual(result[0].score, 0.95)
        # Non-expanded chunk beats expanded chunk on tie (0.90).
        self.assertEqual(result[1].chunk_id, "c3")
        self.assertEqual(result[2].chunk_id, "c2")
        self.assertEqual(len({r.chunk_id for r in result}), 8)

    def test_deduplicate_fallback_when_chunk_id_empty(self) -> None:
        a = _make_chunk(0, score=0.8, chunk_id="", source_url="https://example.com/a", text="alpha")
        b = _make_chunk(0, score=0.9, chunk_id="", source_url="https://example.com/a", text="alpha")
        c = _make_chunk(1, score=0.7, chunk_id="", source_url="https://example.com/a", text="beta")

        result = deduplicate_and_limit([a, b, c], k=8)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].score, 0.9)

    def test_hybrid_retriever_caps_expanded_23_chunks_to_top_k(self) -> None:
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever._searcher = MagicMock()
        retriever._store = MagicMock()
        retriever._reranker = MagicMock()

        primary = [_make_chunk(i * 3, score=0.95 - i * 0.05) for i in range(8)]
        # Simulate _expand_context expanding 8 primary chunks into 23 chunks.
        expanded_23 = []
        for idx, p in enumerate(primary):
            expanded_23.append(p)
            expanded_23.append(_make_chunk(p.chunk_index + 1, score=p.score * 0.8, expanded=True))
            if idx < 7:
                expanded_23.append(_make_chunk(p.chunk_index + 2, score=p.score * 0.8, expanded=True))
        self.assertEqual(len(expanded_23), 23)

        retriever._semantic_search = MagicMock(return_value=primary)
        retriever._bm25_search = MagicMock(return_value=primary)
        retriever._reranker.rerank = MagicMock(return_value=primary)
        retriever._expand_context = MagicMock(return_value=expanded_23)

        results = retriever.retrieve("how does asyncio work?", k=8, rerank=True, expand_context=True)

        self.assertEqual(len(results), 8)
        self.assertEqual(len({r.chunk_id for r in results}), 8)


class TestTokenBudgeting(unittest.TestCase):
    def test_trim_chat_history_bounds_messages_and_tokens(self) -> None:
        history = [
            HumanMessage(content="turn 1 " + "x " * 120),
            AIMessage(content="reply 1 " + "y " * 120),
            HumanMessage(content="turn 2 short"),
            AIMessage(content="reply 2 short"),
            HumanMessage(content="turn 3 short"),
            AIMessage(content="reply 3 short"),
        ]
        trimmed = trim_chat_history(history, max_messages=4, max_tokens=60)
        self.assertLessEqual(len(trimmed), 4)
        self.assertEqual([m.content for m in trimmed], [
            "turn 2 short",
            "reply 2 short",
            "turn 3 short",
            "reply 3 short",
        ])

    def test_calculate_request_budget_accounts_for_all_components(self) -> None:
        history = [HumanMessage(content="Previous question " * 20)]
        budget = calculate_request_budget(
            question="What is TaskGroup?",
            chat_history=history,
            context_budget=3000,
            total_budget=6500,
            completion_allowance=1024,
        )
        self.assertEqual(budget["completion_tokens"], 1024)
        self.assertGreater(budget["system_tokens"], 0)
        self.assertGreater(budget["question_tokens"], 0)
        self.assertGreater(budget["history_tokens"], 0)
        self.assertLessEqual(
            budget["overhead_tokens"] + budget["effective_context_budget"],
            budget["total_budget"],
        )

    def test_select_chunks_within_budget_keeps_highest_relevance_and_fits_budget(self) -> None:
        # Each chunk ~500 tokens; budget 1500 should select top 2-3 highest-scoring chunks.
        long_text = "asyncio gather task coroutine awaitable event loop " * 70
        chunks = [
            _make_chunk(1, score=0.40, text=long_text),
            _make_chunk(2, score=0.95, text=long_text),
            _make_chunk(3, score=0.88, text=long_text),
            _make_chunk(4, score=0.82, text=long_text),
            _make_chunk(5, score=0.05, text=long_text),  # below min_score
        ]
        selected = select_chunks_within_budget(
            chunks,
            token_budget=1200,
            top_k=8,
            min_score=0.1,
        )
        self.assertGreaterEqual(len(selected), 1)
        self.assertLessEqual(len(selected), 3)
        self.assertEqual(selected[0].chunk_id, "chunk-2")
        self.assertTrue(all(c.score >= 0.1 for c in selected))
        formatted = format_context(selected, db_count=100)
        self.assertLessEqual(count_tokens(formatted), 1200)

    def test_oversized_single_chunk_is_truncated_to_fit_budget(self) -> None:
        huge = _make_chunk(1, score=0.99, text=("token " * 1500))
        selected = select_chunks_within_budget([huge], token_budget=400, top_k=8)
        self.assertEqual(len(selected), 1)
        self.assertLessEqual(count_tokens(format_context(selected, db_count=10)), 400)


class TestPipelineSinglePassAndErrors(unittest.TestCase):
    def _build_mock_pipeline(self, docs_per_call: list[list[SearchResult]], llm_fn):
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.library_filter = None
        pipeline.top_k = 8
        pipeline._llm = RunnableLambda(llm_fn)
        pipeline._searcher = MagicMock()
        pipeline._searcher.count.return_value = 3664
        pipeline._graph = pipeline._build_graph()

        call_iter = iter(docs_per_call)

        def fake_retrieve(query, library_filter):
            return next(call_iter)

        pipeline._retrieve = MagicMock(side_effect=fake_retrieve)
        return pipeline

    def test_stream_response_retrieves_once_and_matches_sources(self) -> None:
        docs = [_make_chunk(i, score=0.9 - i * 0.05, words=60) for i in range(1, 6)]
        pipeline = self._build_mock_pipeline(
            [docs],
            lambda _inp: AIMessage(content="Answer citing [1] and [2]."),
        )

        with patch.object(settings, "multi_hop_enabled", False):
            tokens, response = pipeline.stream_response("Explain asyncio")
            output = "".join(tokens)

        self.assertIn("Answer citing [1]", output)
        self.assertEqual(pipeline._retrieve.call_count, 1)
        self.assertEqual(response.retrieved_count, len(response.sources))
        for idx in range(1, len(response.sources) + 1):
            self.assertIn(f"### [{idx}]", response.context)

    def test_multi_hop_preserves_hop_and_enforces_final_top_k(self) -> None:
        # Hop 0 returns 6 thin chunks (<200 words); hop 1 returns 6 more chunks -> capped at 8.
        hop0 = [_make_chunk(i, score=0.9 - i * 0.02, words=20) for i in range(1, 7)]
        hop1 = [_make_chunk(i, score=0.85 - (i - 10) * 0.02, words=20) for i in range(10, 16)]
        pipeline = self._build_mock_pipeline(
            [hop0, hop1],
            lambda _inp: AIMessage(content="asyncio TaskGroup exception handling"),
        )

        with (
            patch.object(settings, "multi_hop_enabled", True),
            patch.object(settings, "multi_hop_max_hops", 1),
            patch.object(settings, "multi_hop_min_words", 200),
        ):
            tokens, response = pipeline.stream_response("How does TaskGroup work?")
            _ = "".join(tokens)

        self.assertEqual(pipeline._retrieve.call_count, 2)
        self.assertEqual(response.hops_used, 1)
        self.assertLessEqual(len(response.sources), 8)

    def test_groq_413_and_429_handled_gracefully_without_retry(self) -> None:
        class FakeAPIError(Exception):
            def __init__(self, status_code: int, message: str):
                super().__init__(message)
                self.status_code = status_code

        err_413 = _format_llm_error(
            FakeAPIError(413, "Error code: 413 - {'error': {'code': 'rate_limit_exceeded', 'message': 'Request too large'}}")
        )
        self.assertIn("413", err_413)

        err_429 = _format_llm_error(
            FakeAPIError(429, "Error code: 429 - Too Many Requests")
        )
        self.assertIn("429", err_429)

        docs = [_make_chunk(1, score=0.9, words=60)]
        calls = {"count": 0}

        def failing_llm(_inp):
            calls["count"] += 1
            raise FakeAPIError(413, "Request too large for model")

        pipeline = self._build_mock_pipeline([docs], failing_llm)
        with patch.object(settings, "multi_hop_enabled", False):
            resp = pipeline.ask("Explain asyncio")

        self.assertEqual(calls["count"], 1)
        self.assertIn("413", resp.answer)


if __name__ == "__main__":
    unittest.main()
