"""evals/e0_label.py with fake labellers: pick, read with checked quotes, agreement and the 2-of-3 decision.
No models, Qdrant or course data."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import e0_label  # noqa: E402

from ragapp.documents import Document  # noqa: E402

DOCS = {d.id: d for d in [
    Document(id="Year2/BlockB", text="Week 3: demo day on Friday 4 December.", source="x",
             metadata={"title": "BlockB", "year": "Year2", "block": "BlockB"}),
    Document(id="General/VPNAccess", text="Install the VPN client and log in with your account.", source="x",
             metadata={"title": "VPN", "year": "", "block": ""}),
]}
QUESTIONS = [{"id": "q1", "question": "demo day when", "user_context": {"today": "2026-12-02", "year": "Year2",
                                                                         "block": "BlockB"}},
             {"id": "q2", "question": "where can i park", "user_context": {"today": "2026-12-02", "year": "Year2",
                                                                            "block": "BlockB"}}]


def labeller(pick: dict[str, list[str]], quotes: dict[str, str]):
    """A fake model: picks pages per question text, answers 'yes' with a quote when the page text has it."""
    calls = []

    def invoke(prompt: str) -> str:
        calls.append(prompt)
        question = re.search(r'The question: "([^"]*)"', prompt).group(1)
        if "Below is every page" in prompt:
            return json.dumps({"pages": pick.get(question, [])})
        quote = quotes.get(question, "")
        return json.dumps({"answers": "yes" if quote and quote in prompt else "no", "quote": quote})

    invoke.calls = calls
    return invoke


def test_label_picks_reads_checks_quotes_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(e0_label, "WORK", tmp_path)
    fake = labeller({"demo day when": ["Year2/BlockB", "not/a/page"]}, {"demo day when": "demo day on Friday 4 December"})
    results = e0_label.label("A", "fake", "m", QUESTIONS, DOCS, invoke=fake)
    assert results[0] == {"id": "q1", "picked": ["Year2/BlockB"], "behaviour": "answer", "pages": ["Year2/BlockB"],
                          "evidence": {"Year2/BlockB": "demo day on Friday 4 December"}}
    assert results[1]["behaviour"] == "dont_know" and results[1]["pages"] == []
    assert "General/VPNAccess | VPN" in fake.calls[0]  # the whole page list, not our search
    assert "Year 2" in fake.calls[0]  # the asker's year and block, from the calendar
    calls = len(fake.calls)
    e0_label.label("A", "fake", "m", QUESTIONS, DOCS, invoke=fake)
    assert len(fake.calls) == calls  # every answer reused


def test_a_yes_without_a_quote_in_the_page_does_not_count(tmp_path, monkeypatch):
    monkeypatch.setattr(e0_label, "WORK", tmp_path)

    def invoke(prompt):
        if "Below is every page" in prompt:
            return '{"pages": ["Year2/BlockB"]}'
        return '{"answers": "yes", "quote": "made up words"}'

    assert e0_label.label("A", "fake", "m", QUESTIONS[:1], DOCS, invoke=invoke)[0]["behaviour"] == "dont_know"


def test_agreement_and_the_two_of_three_decision():
    yes_b = {"behaviour": "answer", "pages": ["Year2/BlockB"], "evidence": {"Year2/BlockB": "demo"}}
    yes_both = {"behaviour": "answer", "pages": ["Year2/BlockB", "General/VPNAccess"],
                "evidence": {"Year2/BlockB": "demo", "General/VPNAccess": "vpn"}}
    no = {"behaviour": "dont_know", "pages": [], "evidence": {}}
    assert e0_label.agrees(yes_b, yes_both) and not e0_label.agrees(yes_b, no)
    assert e0_label.decide([yes_b, yes_both])["pages"] == ["Year2/BlockB"]  # pages both named
    assert e0_label.decide([yes_b, no]) is None  # disputed: needs a third
    assert e0_label.decide([yes_b, no, yes_both])["pages"] == ["Year2/BlockB"]
    assert e0_label.decide([yes_b, no, no])["behaviour"] == "dont_know"
