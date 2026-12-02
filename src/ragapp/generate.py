"""Query time, step 2: give the retrieved chunks to the LLM and get a cited answer.

The prompt is a LangChain ChatPromptTemplate (system rules + a question message with {placeholders}); generate()
pipes it into the chat model: prompt | model. Filled-in values are inserted as they are, so a brace in a course
page can never be read as a placeholder.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from ragapp import llm

SYSTEM_PROMPT = """You answer questions from students of the Applied Data Science & AI programme \
at Breda University of Applied Sciences.

Rules:
- Use ONLY the numbered context passages below. Do not use outside knowledge.
- After each claim, cite the passage(s) it comes from, like [1] or [2][3].
- If the context does not contain the answer, reply exactly: I don't know
- If a "Student" line is given, use it to understand "today", "this week", "my block" and similar.
- Be concise: a few sentences, or short steps for "how do I" questions."""

# CALENDAR_FACTS=1 (calendar_facts.py): the Calendar lines are written by code from calendar.yaml and count as a source.
# They already say today's week or break, so with them the Student line needs no source status of its own.
CALENDAR_PROMPT = SYSTEM_PROMPT.replace(
    "- Use ONLY the numbered context passages below. Do not use outside knowledge.",
    "- Use ONLY the numbered context passages below and the Calendar lines. Do not use outside knowledge.",
).replace(
    "- If the context does not contain the answer, reply exactly: I don't know",
    "- If neither the passages nor the Calendar lines contain the answer, reply exactly: I don't know",
).replace(
    '- If a "Student" line is given, use it to understand "today", "this week", "my block" and similar.',
    """- If a "Student" line is given, use it to understand "today", "this week", "my block" and similar.
- The "Calendar" lines come from the official academic calendar, written by code: today's teaching week or break,
  the dates of weeks, days and blocks, holidays and days BUas is closed. They are a source too and need no citation.""",
)


def system_prompt(calendar: bool = False) -> str:
    return CALENDAR_PROMPT if calendar else SYSTEM_PROMPT


QUESTION_TEMPLATE = "Context:\n\n{context}\n\n{student_line}{calendar_lines}Question: {question}"
ANSWER_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", QUESTION_TEMPLATE)])
CALENDAR_ANSWER_PROMPT = ChatPromptTemplate.from_messages([("system", CALENDAR_PROMPT), ("human", QUESTION_TEMPLATE)])


def prompt_inputs(question: str, chunks: list[dict], student: str = "", calendar: list[str] = ()) -> dict:
    """The values for the template's placeholders. The chunks are numbered so the model can cite them as [1], [2], ...

    student: e.g. "Today is Tuesday 24 November 2026. The student is in Year 2, Block B, week 3 (...)".
    calendar: facts from calendar_facts.py, one per line.
    """
    passages = [f"[{number}] (page: {chunk['title']})\n{chunk['text']}" for number, chunk in enumerate(chunks, start=1)]
    return {
        "context": "\n\n".join(passages),
        "student_line": f"Student: {student}\n\n" if student else "",
        "calendar_lines": "Calendar:\n" + "\n".join(f"- {fact}" for fact in calendar) + "\n\n" if calendar else "",
        "question": question,
    }


def build_prompt(question: str, chunks: list[dict], student: str = "", calendar: list[str] = ()) -> str:
    """The question message as the model reads it."""
    return QUESTION_TEMPLATE.format(**prompt_inputs(question, chunks, student, calendar))


def generate(question: str, chunks: list[dict], student: str = "", calendar: list[str] = (), on_token=None) -> str:
    """on_token: stream the answer piece by piece (llm.chat); the full answer is returned either way."""
    prompt = CALENDAR_ANSWER_PROMPT if calendar else ANSWER_PROMPT
    chain = prompt | RunnableLambda(lambda filled: llm.chat(filled.to_messages(), on_token))
    return chain.invoke(prompt_inputs(question, chunks, student, calendar))
