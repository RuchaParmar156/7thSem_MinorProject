"""
ui/quiz.py
----------
Streamlit Quiz Generator tab/view for DocAI.

Matches the dark glassmorphism theme of ``ui/app.py``, preserves quiz state
across Streamlit reruns, scores answers locally in Python, and never reveals
correct answers before submission.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

import streamlit as st

from config.logging_config import get_logger
from pipeline.quiz_chain import (
    QuizGenerationResult,
    QuizPipeline,
    QuizQuestion,
    QuizScoreResult,
    score_quiz,
)
from utils.helpers import count_documents

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pure session-state helpers (unit-testable without Streamlit runtime)
# ---------------------------------------------------------------------------

def init_quiz_state(state: MutableMapping[str, Any]) -> None:
    """Initialise quiz-specific session state keys if absent."""
    defaults: dict[str, Any] = {
        "quiz_questions": [],
        "quiz_answers": {},
        "quiz_submitted": False,
        "quiz_score_result": None,
        "quiz_error": "",
        "quiz_warnings": [],
        "quiz_meta": {},
        "quiz_attempt": 0,
    }
    for key, val in defaults.items():
        if key not in state:
            state[key] = val


def apply_generation_result(
    state: MutableMapping[str, Any],
    result: QuizGenerationResult,
) -> None:
    """Store generated quiz questions and reset answer/submission state."""
    state["quiz_questions"] = list(result.questions)
    state["quiz_answers"] = {q.question_id: None for q in result.questions}
    state["quiz_submitted"] = False
    state["quiz_score_result"] = None
    state["quiz_error"] = result.error or ""
    state["quiz_warnings"] = list(result.warnings)
    state["quiz_meta"] = {
        "library": result.library,
        "topic": result.topic,
        "difficulty": result.difficulty,
        "requested_count": result.requested_count,
        "generated_count": result.generated_count,
        "batches_used": result.batches_used,
        "total_tokens_used": result.total_tokens_used,
    }
    state["quiz_attempt"] = int(state.get("quiz_attempt", 0)) + 1


def reset_quiz_answers(state: MutableMapping[str, Any]) -> None:
    """Reset user answers for retaking the existing quiz without regenerating."""
    questions: list[QuizQuestion] = state.get("quiz_questions", [])
    state["quiz_answers"] = {q.question_id: None for q in questions}
    state["quiz_submitted"] = False
    state["quiz_score_result"] = None
    state["quiz_attempt"] = int(state.get("quiz_attempt", 0)) + 1


def clear_quiz_state(state: MutableMapping[str, Any]) -> None:
    """Clear the active quiz so the user can configure and generate a new one."""
    state["quiz_questions"] = []
    state["quiz_answers"] = {}
    state["quiz_submitted"] = False
    state["quiz_score_result"] = None
    state["quiz_error"] = ""
    state["quiz_warnings"] = []
    state["quiz_meta"] = {}
    state["quiz_attempt"] = int(state.get("quiz_attempt", 0)) + 1


# ---------------------------------------------------------------------------
# Cached pipeline loader
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _load_quiz_pipeline() -> QuizPipeline:
    return QuizPipeline()


# ---------------------------------------------------------------------------
# UI rendering
# ---------------------------------------------------------------------------

def render_quiz_page() -> None:
    """Render the complete Quiz Generator interface."""
    init_quiz_state(st.session_state)

    st.markdown(
        """
        <div style="margin-bottom:1.5rem;">
            <h1 style="font-size:2rem;font-weight:700;background:linear-gradient(135deg,#38bdf8,#818cf8,#34d399);
                       -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0;">
                Dynamic Quiz Generator
            </h1>
            <p style="color:var(--text-muted);margin:0.25rem 0 0;font-size:0.9rem;">
                Test your knowledge with documentation-grounded multiple-choice quizzes
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    doc_counts = count_documents()
    library_options = ["All libraries"] + sorted(doc_counts.keys())

    # ── Configuration panel ────────────────────────────────────────────────
    with st.container():
        st.markdown('<div class="source-card">', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns([2, 2, 1.3, 1.2])

        with col1:
            selected_library = st.selectbox(
                "Knowledge Base / Library",
                options=library_options,
                key="quiz_cfg_library",
            )
        with col2:
            topic_input = st.text_input(
                "Topic (optional)",
                placeholder="e.g. asyncio, decorators, lists…",
                key="quiz_cfg_topic",
            )
        with col3:
            difficulty_label = st.selectbox(
                "Difficulty",
                options=["Easy", "Medium", "Hard"],
                index=1,
                key="quiz_cfg_difficulty",
            )
        with col4:
            question_count = st.selectbox(
                "Questions",
                options=[5, 10, 15, 20],
                index=0,
                key="quiz_cfg_count",
            )

        generate_clicked = st.button(
            "✨ Generate Quiz",
            key="btn_generate_quiz",
            use_container_width=False,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if generate_clicked:
        _run_quiz_generation(
            library=selected_library,
            topic=topic_input.strip(),
            difficulty=difficulty_label.lower(),  # type: ignore[arg-type]
            num_questions=int(question_count),
        )

    # ── Error / warning banners ────────────────────────────────────────────
    if st.session_state.quiz_error:
        st.error(st.session_state.quiz_error)
        # If a fatal error produced zero questions, show recovery hints and stop.
        if not st.session_state.quiz_questions:
            st.info(
                "💡 **Tips to resolve this:**\n"
                "- Try reducing the question count (e.g. 5 instead of 10)\n"
                "- Narrow the topic to something specific (e.g. \"list comprehensions\")\n"
                "- Select a specific library instead of **All libraries**\n"
                "- Wait a moment and try again (Groq TPM limit may have been hit)"
            )
            return

    for warn in st.session_state.quiz_warnings:
        if "Generated " in warn and "requested questions" in warn:
            st.warning(warn)

    questions: list[QuizQuestion] = st.session_state.quiz_questions
    if not questions:
        st.info(
            "Select a library, difficulty, and question count above, then click **Generate Quiz**."
        )
        return

    # ── Active quiz vs. submitted results ──────────────────────────────────
    if not st.session_state.quiz_submitted:
        _render_active_quiz(questions)
    else:
        _render_quiz_results(st.session_state.quiz_score_result)


def _run_quiz_generation(
    library: str,
    topic: str,
    difficulty: str,
    num_questions: int,
) -> None:
    """Invoke QuizPipeline with a live loading indicator and store results."""
    pipeline = _load_quiz_pipeline()
    progress_bar = st.progress(0.0, text="Retrieving documentation chunks…")

    def _on_progress(done: int, total: int, msg: str) -> None:
        frac = min(1.0, max(0.05, done / max(total, 1)))
        progress_bar.progress(frac, text=msg)

    with st.spinner("Generating documentation-grounded quiz…"):
        result = pipeline.generate_quiz(
            library=library,
            topic=topic,
            difficulty=difficulty,  # type: ignore[arg-type]
            num_questions=num_questions,
            progress_callback=_on_progress,
        )

    progress_bar.empty()
    apply_generation_result(st.session_state, result)
    st.rerun()


def _render_active_quiz(questions: list[QuizQuestion]) -> None:
    """Render interactive MCQ radio buttons without revealing answers."""
    meta = st.session_state.quiz_meta or {}
    attempt = st.session_state.quiz_attempt

    st.markdown(
        f'<div style="margin:0.75rem 0 1rem;">'
        f'<span class="badge badge-purple">{meta.get("library", "All libraries")}</span> '
        f'<span class="badge badge-blue">{str(meta.get("difficulty", "medium")).title()}</span> '
        f'<span class="badge badge-green">{len(questions)} Questions</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    for idx, q in enumerate(questions, start=1):
        diff_badge = (
            "badge-green" if q.difficulty == "easy"
            else "badge-yellow" if q.difficulty == "medium"
            else "badge-purple"
        )
        st.markdown(
            f'<div class="source-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">'
            f'<span class="badge badge-blue">Question {idx} of {len(questions)}</span>'
            f'<div><span class="badge {diff_badge}">{q.difficulty.title()}</span> '
            f'<span class="badge badge-purple">{q.topic}</span></div>'
            f'</div>'
            f'<div style="font-size:1rem;font-weight:600;margin-top:0.35rem;">{q.question}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        option_indices = list(range(len(q.options)))
        current_sel: Optional[int] = st.session_state.quiz_answers.get(q.question_id)
        selected_idx = st.radio(
            label=f"Select answer for question {idx}",
            options=option_indices,
            index=current_sel if current_sel in option_indices else None,
            format_func=lambda i, opts=q.options: f"{chr(65 + i)}. {opts[i]}",
            key=f"quiz_radio_{attempt}_{q.question_id}",
            label_visibility="collapsed",
        )
        st.session_state.quiz_answers[q.question_id] = selected_idx

    st.divider()
    col_sub, col_clr = st.columns([1, 1])
    with col_sub:
        if st.button("✅ Submit Quiz", key="btn_submit_quiz", use_container_width=True):
            result = score_quiz(questions, st.session_state.quiz_answers)
            st.session_state.quiz_score_result = result
            st.session_state.quiz_submitted = True
            st.rerun()
    with col_clr:
        if st.button("🔄 Generate New Quiz", key="btn_reset_before_submit", use_container_width=True):
            clear_quiz_state(st.session_state)
            st.rerun()


def _render_quiz_results(score_result: Optional[QuizScoreResult]) -> None:
    """Render local evaluation metrics, explanations, and documentation sources."""
    if score_result is None:
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📋 Total", score_result.total_questions)
    c2.metric("✅ Correct", score_result.correct_answers)
    c3.metric("❌ Incorrect", score_result.incorrect_answers)
    c4.metric("⬜ Unanswered", score_result.unanswered_questions)
    c5.metric("🎯 Score", f"{score_result.percentage_score:.1f}%")

    st.divider()

    for idx, item in enumerate(score_result.details, start=1):
        if item.is_correct:
            status_badge = '<span class="badge badge-green">✅ Correct</span>'
        elif item.is_unanswered:
            status_badge = '<span class="badge badge-yellow">⬜ Unanswered</span>'
        else:
            status_badge = '<span class="badge" style="background:rgba(248,113,113,.15);color:#f87171;border:1px solid rgba(248,113,113,.35);">❌ Incorrect</span>'

        user_ans_text = (
            f"{chr(65 + item.selected_index)}. {item.options[item.selected_index]}"
            if item.selected_index is not None
            else "Unanswered"
        )
        correct_ans_text = f"{chr(65 + item.correct_index)}. {item.options[item.correct_index]}"

        st.markdown(
            f"""
            <div class="source-card">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
                <span class="badge badge-blue">Q{idx} · {item.topic}</span>
                {status_badge}
              </div>
              <div style="font-weight:600;font-size:0.98rem;margin-bottom:0.5rem;">
                {item.question}
              </div>
              <div style="font-size:0.88rem;margin-bottom:0.25rem;">
                <b>Your answer:</b> {user_ans_text}
              </div>
              <div style="font-size:0.88rem;margin-bottom:0.4rem;color:var(--accent3);">
                <b>Correct answer:</b> {correct_ans_text}
              </div>
              <div style="font-size:0.85rem;color:var(--text-muted);margin-bottom:0.4rem;">
                <b>Explanation:</b> {item.explanation}
              </div>
              <div style="font-size:0.78rem;">
                <a href="{item.source_url}" target="_blank" style="color:var(--accent);text-decoration:none;">
                  🔗 Documentation Source
                </a>
                <span style="color:var(--text-muted);margin-left:0.6rem;">
                  (chunk: <code>{item.source_chunk_id}</code>)
                </span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    col_retake, col_new = st.columns(2)
    with col_retake:
        if st.button("🔁 Retake Quiz", key="btn_retake_quiz", use_container_width=True):
            reset_quiz_answers(st.session_state)
            st.rerun()
    with col_new:
        if st.button("✨ Generate New Quiz", key="btn_new_quiz", use_container_width=True):
            clear_quiz_state(st.session_state)
            st.rerun()
