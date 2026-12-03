from datetime import date

import ragapp.rewrite as rewrite
from ragapp.student import StudentContext


def test_expand_strips_year_block_week_the_model_adds(monkeypatch):
    monkeypatch.setattr(rewrite.llm, "chat", lambda messages: "Year 2 Block B week 3 Keras backend TensorFlow")
    assert rewrite.expand_query("keras backend") == "Keras backend TensorFlow"


def test_expand_keeps_year_block_the_question_itself_names(monkeypatch):
    monkeypatch.setattr(rewrite.llm, "chat", lambda messages: "Year 2 Block A data quality report deadline")
    assert "Block A" in rewrite.expand_query("deadline data quality report year 2 block a")


class DictCache:
    def __init__(self):
        self.entries = {}

    def get(self, question):
        return self.entries.get(question)

    def set(self, question, expansion):
        self.entries[question] = expansion


def test_expansion_is_cached_and_reused(monkeypatch):
    calls = []
    monkeypatch.setattr(rewrite.llm, "chat", lambda messages: calls.append(1) or "Year 2 Keras backend TensorFlow")
    monkeypatch.setattr(rewrite, "cache", DictCache())

    assert rewrite.expand_query("keras backend") == "Keras backend TensorFlow"
    assert rewrite.expand_query("keras backend") == "Keras backend TensorFlow"  # from the cache
    assert len(calls) == 1
    assert rewrite.cache.entries == {"keras backend": "Year 2 Keras backend TensorFlow"}  # the LLM's line, unedited


def test_empty_expansion_is_not_cached(monkeypatch):
    monkeypatch.setattr(rewrite.llm, "chat", lambda messages: "")
    monkeypatch.setattr(rewrite, "cache", DictCache())
    assert rewrite.expand_query("keras backend") == "keras backend"
    assert rewrite.cache.entries == {}


def test_no_cache_by_default():
    assert rewrite.cache is None  # evals and scripts run without Redis; the API turns it on (api.py, lifespan)


def test_code_adds_student_week_only_for_time_questions(monkeypatch):
    monkeypatch.setattr(rewrite, "expand_query", lambda q: q + " expanded")
    monkeypatch.setattr(rewrite, "search_phrase", lambda s: "Year 2 Block B week 3")
    student = StudentContext(today=date(2026, 11, 24), year="Year2", block="BlockB")

    assert rewrite.search_queries("whats due this week", student) == [
        "Year 2 Block B week 3 whats due this week",
        "Year 2 Block B week 3 whats due this week expanded",
    ]
    assert rewrite.search_queries("keras backend", student) == ["keras backend", "keras backend expanded"]
    # names its own block: no student context added
    assert rewrite.search_queries("year 2 block a deadline", student)[0] == "year 2 block a deadline"


# ---------------------------------------------------------------- follow-ups: standalone_question


def test_no_history_means_no_llm_call(monkeypatch):
    def fail(messages):
        raise AssertionError("no LLM call without history")

    monkeypatch.setattr(rewrite.llm, "chat", fail)
    assert rewrite.standalone_question("and when is it due?", []) == "and when is it due?"
    assert rewrite.standalone_question("and when is it due?", None) == "and when is it due?"


def test_follow_up_is_rewritten_with_the_earlier_turns(monkeypatch):
    sent = []
    monkeypatch.setattr(rewrite.llm, "chat",
                        lambda messages: sent.append(messages[0]["content"]) or "When is the data report due?\nextra")
    history = [{"question": "what is the data report?", "answer": "A report on data quality [1]."}]
    assert rewrite.standalone_question("and when is it due?", history) == "When is the data report due?"
    assert "Student: what is the data report?" in sent[0]
    assert "Assistant: A report on data quality [1]." in sent[0]
    assert "Latest message: and when is it due?" in sent[0]


def test_only_the_last_turns_and_short_answers_are_sent(monkeypatch):
    sent = []
    monkeypatch.setattr(rewrite.llm, "chat", lambda messages: sent.append(messages[0]["content"]) or "q")
    history = [{"question": f"question {i}", "answer": "x" * 1000} for i in range(6)]
    rewrite.standalone_question("and that?", history)
    assert "question 2" not in sent[0] and "question 3" in sent[0] and "question 5" in sent[0]
    assert "x" * rewrite.ANSWER_CHARS in sent[0] and "x" * (rewrite.ANSWER_CHARS + 1) not in sent[0]


def test_empty_rewrite_keeps_the_question(monkeypatch):
    monkeypatch.setattr(rewrite.llm, "chat", lambda messages: "")
    assert rewrite.standalone_question("and when?", [{"question": "q", "answer": "a"}]) == "and when?"
