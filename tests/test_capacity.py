"""capacity.py: the daily question budget and the answer slots both follow from one number, the LLM capacity."""

import importlib

import pytest

from ragapp import capacity, config


def test_todays_capacity_gives_todays_limits():
    """900 calls a day: 300 questions a day, 4 answers at once (the values before there was one setting)."""
    assert config.LLM_CALLS_PER_DAY == 900
    assert (config.SERVER_QUESTIONS_PER_DAY, config.MAX_CONCURRENT_ANSWERS) == (300, 4)


def test_the_budget_never_sends_more_calls_than_the_capacity():
    for calls in (3, 100, 900, 901, 902, 20_000):
        assert capacity.questions_per_day(calls) * capacity.CALLS_PER_QUESTION <= calls


def test_erlang_b_matches_the_textbook_values():
    """Known values of the formula: 1 slot turns away load/(1+load); a published table gives 2% for 4 slots at about
    1.09 erlang, and 1% for 10 slots at 4.46."""
    assert capacity.erlang_b(1.0, 1) == pytest.approx(0.5)
    assert capacity.erlang_b(1.0, 0) == 1.0
    assert capacity.erlang_b(1.09, 4) == pytest.approx(0.02, abs=0.0005)
    assert capacity.erlang_b(4.46, 10) == pytest.approx(0.01, abs=0.0005)


def test_the_slots_are_the_fewest_that_keep_the_worst_burst_under_the_limit():
    for budget in (100, 300, 3000, 6500):
        slots = capacity.answer_slots(budget)
        load = budget / (capacity.BURST_MINUTES * 60) * capacity.ANSWER_SECONDS
        assert capacity.erlang_b(load, slots) <= capacity.TURNED_AWAY
        assert slots == 1 or capacity.erlang_b(load, slots - 1) > capacity.TURNED_AWAY


def test_more_capacity_never_gives_fewer_slots():
    slots = [capacity.answer_slots(capacity.questions_per_day(calls)) for calls in range(3, 60_000, 300)]
    assert slots == sorted(slots)
    assert capacity.answer_slots(0) == 1  # no budget still leaves one slot: the limits refuse the questions


def test_ten_times_the_capacity_is_ten_times_the_budget_but_not_ten_times_the_slots():
    """Many questions at once even out: 10x the questions need fewer than 10x the slots for the same 2% (Erlang B)."""
    budget = capacity.questions_per_day(9000)
    assert budget == 10 * config.SERVER_QUESTIONS_PER_DAY
    assert config.MAX_CONCURRENT_ANSWERS < capacity.answer_slots(budget) < 10 * config.MAX_CONCURRENT_ANSWERS


def test_the_capacity_is_set_with_one_variable(monkeypatch):
    monkeypatch.setenv("LLM_CALLS_PER_DAY", "9000")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.SERVER_QUESTIONS_PER_DAY == 3000
        assert reloaded.MAX_CONCURRENT_ANSWERS == capacity.answer_slots(3000)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize("old", ["MAX_CONCURRENT_ANSWERS", "SERVER_QUESTIONS_PER_DAY"])
def test_an_old_setting_of_its_own_stops_the_start_instead_of_being_ignored(monkeypatch, old):
    monkeypatch.setenv(old, "32")
    try:
        with pytest.raises(RuntimeError, match="LLM_CALLS_PER_DAY"):
            importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_the_slots_stop_where_the_embedding_stops_keeping_up():
    """400 questions a minute (6.7 a second) x 6.5 s an answer: 43 answers at once keep the embedder busy; a 44th
    only waits there. A budget that needs fewer slots keeps its own."""
    assert capacity.embedding_slots(400) == 43
    assert capacity.slots(129, 400) == 43  # load test 2's 96,000 calls a day: 129 slots, most of them waiting
    assert capacity.slots(4, 400) == 4  # today's LLM capacity is far below the embedding's
    assert capacity.embedding_slots(0) == 1


def test_with_the_embedding_s_slots_full_the_last_question_waits_less_than_the_embedding_timeout():
    """Every other slot's question ahead of it, at the embedder's rate: the slots never let in a question that
    then fails at QUESTION_EMBED_TIMEOUT (load test 2: 17-46% failed so at 96-128 students)."""
    for per_minute in (60, 400, 1000, 6000):
        wait = capacity.embedding_slots(per_minute) / (per_minute / 60)
        assert wait <= capacity.ANSWER_SECONDS < config.QUESTION_EMBED_TIMEOUT


def test_more_embedding_capacity_never_gives_fewer_slots():
    slots = [capacity.embedding_slots(per_minute) for per_minute in range(0, 5000, 7)]
    assert slots == sorted(slots)


def test_the_embedding_capacity_is_a_setting_and_caps_the_slots(monkeypatch):
    monkeypatch.setenv("LLM_CALLS_PER_DAY", "96000")
    monkeypatch.setenv("EMBED_QUESTIONS_PER_MINUTE", "800")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.MAX_CONCURRENT_ANSWERS == capacity.embedding_slots(800) == 86
    finally:
        monkeypatch.undo()
        importlib.reload(config)
