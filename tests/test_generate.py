from langchain_core.messages import convert_to_openai_messages

from ragapp import generate as generate_module
from ragapp import llm
from ragapp.generate import generate


def sent_messages(monkeypatch, *args) -> list[dict]:
    """The messages generate() sends to the model, with the model faked: [system, question message]."""
    sent = []
    monkeypatch.setattr(llm, "chat", lambda messages, on_token=None: sent.append(convert_to_openai_messages(messages)) or "ok")
    generate(*args)
    return sent[0]


def test_the_question_message_numbers_chunks_in_order_and_ends_with_the_question(monkeypatch):
    chunks = [
        {"title": "VPN Access", "text": "Install the VPN client."},
        {"title": "YouTrack", "text": "Log your tasks."},
    ]
    prompt = sent_messages(monkeypatch, "How do I get VPN?", chunks)[1]["content"]

    assert "[1] (page: VPN Access)\nInstall the VPN client." in prompt
    assert "[2] (page: YouTrack)\nLog your tasks." in prompt
    assert prompt.index("[1]") < prompt.index("[2]")
    assert prompt.endswith("Question: How do I get VPN?")


def test_calendar_lines_come_after_the_student_line_and_before_the_question(monkeypatch):
    chunks = [{"title": "VPN Access", "text": "Install the VPN client."}]
    prompt = sent_messages(monkeypatch, "When does week 2 start?", chunks, "Today is Tuesday.",
                           ["Week 2 of Year 2 Block B: ..."])[1]["content"]
    assert "Student: Today is Tuesday.\n\nCalendar:\n- Week 2 of Year 2 Block B: ...\n\nQuestion:" in prompt


def test_no_calendar_section_without_facts(monkeypatch):
    messages = sent_messages(monkeypatch, "q", [{"title": "t", "text": "x"}], "Today is Tuesday.")
    assert "Calendar" not in messages[1]["content"]
    assert messages[0]["content"] == generate_module.SYSTEM_PROMPT


def test_with_calendar_facts_the_prompt_counts_them_as_a_source():
    plain, with_calendar = generate_module.SYSTEM_PROMPT, generate_module.CALENDAR_PROMPT
    assert "Calendar" not in plain
    assert "Use ONLY the numbered context passages below and the Calendar lines" in with_calendar
    assert "If neither the passages nor the Calendar lines contain the answer" in with_calendar
    assert "need no citation" in with_calendar


def test_generate_sends_the_calendar_prompt_only_when_there_are_facts(monkeypatch):
    chunks = [{"title": "t", "text": "x"}]
    plain = sent_messages(monkeypatch, "q", chunks, "Today is Tuesday.")
    with_facts = sent_messages(monkeypatch, "q", chunks, "Today is Tuesday.", ["Week 2 of Year 2 Block B: ..."])
    assert "Calendar" not in plain[0]["content"] and "Calendar" in with_facts[0]["content"]
    assert "Calendar:\n- Week 2" in with_facts[1]["content"]
