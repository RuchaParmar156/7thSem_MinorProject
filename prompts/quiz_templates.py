"""
prompts/quiz_templates.py
-------------------------
Prompt templates and context formatting helpers for the Dynamic Quiz Generator.

Purpose       : Centralise quiz generation prompts so structured MCQ generation
                stays grounded in retrieved documentation chunks and respects
                Groq's token budget.
Dependencies  : langchain-core
"""

from __future__ import annotations

from typing import Any

from langchain_core.prompts import ChatPromptTemplate

QUIZ_SYSTEM_PROMPT = """\
You are **DocAI Quiz Master**, an expert technical educator who creates \
accurate, documentation-grounded multiple-choice questions (MCQs).

## Strict Grounding Rules
1. Generate questions **ONLY** from the Retrieved Documentation Chunks below.
2. **Never** use external knowledge or invent APIs, behaviours, or URLs.
3. Every question MUST reference a valid `source_chunk_id` from the chunks provided.
4. Every question MUST have **exactly 4 distinct answer options** and **1 correct answer** (`correct_index` in 0..3).
5. Do **not** repeat or rephrase questions already listed in "Previously Generated Questions".
6. Difficulty must reflect **reasoning complexity**, not question length:
   - **easy**: Direct concept definitions, syntax, or stated facts from a single chunk.
   - **medium**: Applying concepts, comparing options/parameters, or predicting output/behaviour.
   - **hard**: Multi-step reasoning, subtle edge cases, interactions, or troubleshooting pitfalls.

## Output Format
Return **ONLY** a valid JSON object with a single key `"questions"` containing a JSON array.
Do not include markdown fences, commentary, or extra keys outside the JSON object.

Schema for each item in `"questions"`:
{{
  "question": "Clear, self-contained question text",
  "options": ["Option A", "Option B", "Option C", "Option D"],
  "correct_index": 0,
  "explanation": "Concise explanation citing why the correct option is right based on the docs.",
  "topic": "Specific sub-topic from the chunk",
  "source_chunk_id": "Exact chunk_id from the chunk header"
}}
"""

QUIZ_HUMAN_TEMPLATE = """\
Generate exactly {num_questions} unique **{difficulty}** multiple-choice question(s) \
for library `{library}`{topic_clause}.

Previously Generated Questions (do NOT duplicate or paraphrase):
{existing_questions}

Retrieved Documentation Chunks:
{context}

Return ONLY the JSON object matching the required schema.\
"""

QUIZ_GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", QUIZ_SYSTEM_PROMPT),
        ("human", QUIZ_HUMAN_TEMPLATE),
    ]
)


def format_quiz_chunk(chunk: Any) -> str:
    """Format a single SearchResult chunk with its explicit chunk_id for quiz prompting."""
    chunk_id = getattr(chunk, "chunk_id", "") or "unknown"
    library = getattr(chunk, "library", "") or "docs"
    topic = getattr(chunk, "topic", "") or getattr(chunk, "heading", "") or "general"
    url = getattr(chunk, "source_url", "") or "#"
    header = (
        f"[chunk_id={chunk_id} | library={library} | topic={topic} | url={url}]"
    )
    return f"{header}\n{chunk.text}"


def format_quiz_context(chunks: list[Any]) -> str:
    """Format a list of SearchResult chunks for quiz generation."""
    if not chunks:
        return ""
    return "\n\n---\n\n".join(format_quiz_chunk(c) for c in chunks)
