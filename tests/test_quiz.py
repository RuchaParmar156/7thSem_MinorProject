"""
Lightweight unit tests for the Dynamic Quiz Generation feature.

Covers:
- Structured quiz response validation & metadata source_url resolution
- Duplicate question detection
- Invalid answer index rejection
- Source reference validation
- Token budgeting & sequential TPM pacing
- Local quiz scoring & unanswered questions
- Session state behaviour
- API error handling (HTTP 413, 429, invalid JSON, incomplete quiz)

Run:
    python -m unittest -v tests/test_quiz.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.quiz_chain import (
    QuizGenerationResult,
    QuizPipeline,
    QuizQuestion,
    calculate_quiz_batch_budget,
    score_quiz,
    select_quiz_chunks_within_budget,
    validate_quiz_items,
)
from retrieval.searcher import SearchResult
from ui.quiz import (
    apply_generation_result,
    clear_quiz_state,
    init_quiz_state,
    reset_quiz_answers,
)


def _chunk(cid: str, url: str = "https://docs.python.org/3/library/asyncio.html", words: int = 80) -> SearchResult:
    return SearchResult(
        text=" ".join(f"doc_{cid}_{i}" for i in range(words)),
        score=0.9,
        source_url=url,
        chunk_id=cid,
        chunk_index=1,
        library="python",
        topic="asyncio",
        heading="Coroutines",
    )


def _raw_item(
    question: str = "What keyword defines a coroutine in Python?",
    options: list[str] | None = None,
    correct_index: int | bool = 0,
    source_chunk_id: str = "c1",
) -> dict:
    return {
        "question": question,
        "options": options or ["async def", "def async", "coroutine", "await def"],
        "correct_index": correct_index,
        "explanation": "async def defines a coroutine function.",
        "topic": "asyncio",
        "source_chunk_id": source_chunk_id,
    }


class TestQuizValidation(unittest.TestCase):
    def test_valid_item_resolves_source_url_from_chunk_metadata(self) -> None:
        chunks = {"c1": _chunk("c1", url="https://docs.python.org/3/library/asyncio-task.html")}
        valid, warnings = validate_quiz_items([_raw_item()], chunks, difficulty="medium")

        self.assertEqual(len(valid), 1)
        self.assertEqual(warnings, [])
        self.assertEqual(valid[0].source_chunk_id, "c1")
        self.assertEqual(valid[0].source_url, "https://docs.python.org/3/library/asyncio-task.html")
        self.assertEqual(valid[0].difficulty, "medium")

    def test_duplicate_question_detection(self) -> None:
        chunks = {"c1": _chunk("c1")}
        items = [
            _raw_item(question="What keyword defines a coroutine in Python?"),
            _raw_item(question="  what keyword defines a coroutine in python "),
        ]
        valid, warnings = validate_quiz_items(items, chunks, difficulty="easy")

        self.assertEqual(len(valid), 1)
        self.assertTrue(any("duplicate" in w.lower() for w in warnings))

    def test_invalid_answer_index_rejection(self) -> None:
        chunks = {"c1": _chunk("c1")}
        items = [
            _raw_item(question="Question A?", correct_index=4),
            _raw_item(question="Question B?", correct_index=-1),
            _raw_item(question="Question C?", correct_index=True),
        ]
        valid, warnings = validate_quiz_items(items, chunks, difficulty="hard")

        self.assertEqual(len(valid), 0)
        self.assertEqual(len(warnings), 3)

    def test_duplicate_options_rejected(self) -> None:
        chunks = {"c1": _chunk("c1")}
        items = [_raw_item(options=["same", "Same", "other1", "other2"])]
        valid, warnings = validate_quiz_items(items, chunks, difficulty="easy")

        self.assertEqual(len(valid), 0)
        self.assertTrue(any("distinct" in w.lower() for w in warnings))

    def test_unknown_source_chunk_id_rejected(self) -> None:
        chunks = {"c1": _chunk("c1")}
        items = [_raw_item(source_chunk_id="invented-chunk-99")]
        valid, warnings = validate_quiz_items(items, chunks, difficulty="medium")

        self.assertEqual(len(valid), 0)
        self.assertTrue(any("unknown chunk_id" in w.lower() for w in warnings))


class TestQuizBudgetAndScoring(unittest.TestCase):
    def test_quiz_token_budget_and_chunk_selection(self) -> None:
        budget = calculate_quiz_batch_budget(
            difficulty="hard",
            library="python",
            topic="asyncio",
            existing_questions_text="None",
            total_budget=6500,
            completion_allowance=1024,
        )
        self.assertGreater(budget["effective_context_budget"], 0)
        self.assertGreaterEqual(budget["recommended_batch_size"], 3)
        self.assertLessEqual(budget["recommended_batch_size"], 5)

        chunks = [_chunk(f"c{i}", words=60) for i in range(6)]
        selected = select_quiz_chunks_within_budget(chunks, token_budget=700, max_chunks=6)
        self.assertGreaterEqual(len(selected), 1)
        self.assertLess(len(selected), 6)

    def test_quiz_scoring_with_unanswered_questions(self) -> None:
        questions = [
            QuizQuestion(
                question_id="q1",
                question="Question 1?",
                options=["A", "B", "C", "D"],
                correct_index=1,
                explanation="B is correct.",
                difficulty="easy",
                topic="python",
                source_chunk_id="c1",
                source_url="https://docs.python.org/3/",
            ),
            QuizQuestion(
                question_id="q2",
                question="Question 2?",
                options=["A", "B", "C", "D"],
                correct_index=2,
                explanation="C is correct.",
                difficulty="medium",
                topic="python",
                source_chunk_id="c2",
                source_url="https://docs.python.org/3/",
            ),
            QuizQuestion(
                question_id="q3",
                question="Question 3?",
                options=["A", "B", "C", "D"],
                correct_index=0,
                explanation="A is correct.",
                difficulty="hard",
                topic="python",
                source_chunk_id="c3",
                source_url="https://docs.python.org/3/",
            ),
        ]
        score = score_quiz(questions, {"q1": 1, "q2": 0, "q3": None})

        self.assertEqual(score.total_questions, 3)
        self.assertEqual(score.correct_answers, 1)
        self.assertEqual(score.incorrect_answers, 1)
        self.assertEqual(score.unanswered_questions, 1)
        self.assertEqual(score.percentage_score, 33.3)
        self.assertTrue(score.details[0].is_correct)
        self.assertFalse(score.details[1].is_correct)
        self.assertTrue(score.details[2].is_unanswered)


class TestQuizSessionState(unittest.TestCase):
    def test_session_state_lifecycle_preserves_and_resets_correctly(self) -> None:
        state: dict = {}
        init_quiz_state(state)
        self.assertEqual(state["quiz_questions"], [])
        self.assertFalse(state["quiz_submitted"])

        q = QuizQuestion(
            question_id="q1",
            question="Sample question?",
            options=["A", "B", "C", "D"],
            correct_index=0,
            explanation="A is right.",
            difficulty="easy",
            topic="python",
            source_chunk_id="c1",
            source_url="https://docs.python.org/3/",
        )
        gen = QuizGenerationResult(
            questions=[q],
            library="python",
            topic="basics",
            difficulty="easy",
            requested_count=5,
            generated_count=1,
            batches_used=1,
        )
        apply_generation_result(state, gen)
        self.assertEqual(len(state["quiz_questions"]), 1)
        self.assertEqual(state["quiz_answers"], {"q1": None})
        attempt_after_gen = state["quiz_attempt"]

        # Simulate answering and submitting
        state["quiz_answers"]["q1"] = 0
        state["quiz_submitted"] = True
        state["quiz_score_result"] = score_quiz(state["quiz_questions"], state["quiz_answers"])

        # Retake keeps questions, resets answers, increments attempt
        reset_quiz_answers(state)
        self.assertEqual(len(state["quiz_questions"]), 1)
        self.assertEqual(state["quiz_answers"], {"q1": None})
        self.assertFalse(state["quiz_submitted"])
        self.assertIsNone(state["quiz_score_result"])
        self.assertEqual(state["quiz_attempt"], attempt_after_gen + 1)

        # Clear removes quiz
        clear_quiz_state(state)
        self.assertEqual(state["quiz_questions"], [])
        self.assertEqual(state["quiz_answers"], {})


class TestQuizAPIErrorHandling(unittest.TestCase):
    def test_handles_413_and_429_without_retry(self) -> None:
        class FakeAPIError(Exception):
            def __init__(self, status_code: int, msg: str):
                super().__init__(msg)
                self.status_code = status_code

        for code, expected in [(413, "413"), (429, "429")]:
            calls = {"n": 0}

            def fail_llm(_inp, _code=code):
                calls["n"] += 1
                raise FakeAPIError(_code, f"HTTP {_code} rate limit")

            pipeline = QuizPipeline(
                llm=RunnableLambda(fail_llm),
                searcher=MagicMock(),
                sleep_fn=lambda _: None,
            )
            pipeline.retrieve_quiz_chunks = MagicMock(return_value=[_chunk("c1"), _chunk("c2")])
            res = pipeline.generate_quiz(library="python", difficulty="medium", num_questions=5)

            self.assertEqual(calls["n"], 1)
            self.assertIn(expected, res.error)

    def test_handles_invalid_json_and_incomplete_batches_gracefully(self) -> None:
        responses = iter(
            [
                AIMessage(content="not valid json at all"),
                AIMessage(
                    content=json.dumps(
                        {
                            "questions": [
                                _raw_item("What does asyncio.run do?", source_chunk_id="c1"),
                                _raw_item("How do you await a task?", source_chunk_id="c2"),
                            ]
                        }
                    )
                ),
            ]
        )

        def step_llm(_inp):
            try:
                return next(responses)
            except StopIteration:
                return AIMessage(content='{"questions": []}')

        pipeline = QuizPipeline(
            llm=RunnableLambda(step_llm),
            searcher=MagicMock(),
            sleep_fn=lambda _: None,
        )
        pipeline.retrieve_quiz_chunks = MagicMock(return_value=[_chunk("c1"), _chunk("c2")])
        res = pipeline.generate_quiz(library="python", topic="asyncio", difficulty="medium", num_questions=5)

        self.assertEqual(res.generated_count, 2)
        self.assertEqual(len(res.questions), 2)
        self.assertTrue(any("invalid json" in w.lower() for w in res.warnings))
        self.assertTrue(any("generated 2 of 5" in w.lower() for w in res.warnings))


if __name__ == "__main__":
    unittest.main()
