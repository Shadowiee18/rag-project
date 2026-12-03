"""Answer slots (answer_slots.py), in Redis shared by several API copies."""

import time

import pytest

from ragapp.answer_slots import AnswerSlots, Full, Slot


@pytest.fixture
def two_copies(redis_server):
    """Two clients on one Redis server stand for two copies of the API behind a load balancer."""
    return redis_server(), redis_server()


def test_a_slot_given_back_can_be_taken_again(redis_server):
    slots = AnswerSlots(redis_server(), 2, 60, per_student=1)
    first, second = slots.take("u1"), slots.take("u2")
    assert isinstance(first, Slot) and isinstance(second, Slot)
    assert slots.take("u3") is Full.ALL  # both slots are taken
    slots.give_back(first)
    assert isinstance(slots.take("u3"), Slot)


def test_two_api_copies_share_the_answer_slots(two_copies):
    first, second = (AnswerSlots(client, 2, 60, per_student=1) for client in two_copies)
    taken = first.take("u1")
    assert isinstance(taken, Slot) and isinstance(second.take("u2"), Slot)
    assert first.take("u3") is Full.ALL and second.take("u3") is Full.ALL
    first.give_back(taken)
    assert isinstance(second.take("u3"), Slot)


def test_a_slot_a_crashed_copy_never_gave_back_frees_itself(redis_server):
    """A copy that stops mid-answer (crash, killed container) never calls give_back: its slot must not stay taken,
    neither in the total nor in the student's own share."""
    client = redis_server()
    AnswerSlots(client, 1, 0.05, per_student=1).take("u1")  # this copy then crashes
    restarted = AnswerSlots(client, 1, 0.05, per_student=1)
    assert restarted.take("u1") is Full.STUDENT and restarted.take("u2") is Full.ALL
    time.sleep(0.1)
    assert isinstance(restarted.take("u1"), Slot)


def test_giving_back_one_slot_leaves_the_others_taken(redis_server):
    slots = AnswerSlots(redis_server(), 2, 60, per_student=1)
    first, _ = slots.take("u1"), slots.take("u2")
    slots.give_back(first)
    slots.give_back(first)  # twice (a retry): still only one slot comes free
    assert isinstance(slots.take("u3"), Slot) and slots.take("u4") is Full.ALL


# ---------------------------------------------------------------- one student's share of the slots


def test_one_student_holds_at_most_their_share_of_the_slots(redis_server):
    """Four slots, one each: a student who starts a second answer is refused, and the other slots stay free for others."""
    slots = AnswerSlots(redis_server(), 4, 60, per_student=1)
    mine = slots.take("u1")
    assert isinstance(mine, Slot)
    assert slots.take("u1") is Full.STUDENT
    assert all(isinstance(slots.take(other), Slot) for other in ("u2", "u3", "u4"))
    slots.give_back(mine)
    assert isinstance(slots.take("u1"), Slot)  # their answer is done: the next one may start


def test_the_share_holds_across_api_copies(two_copies):
    """The student's two requests may reach two different copies: they count the same share, in one Redis step."""
    first, second = (AnswerSlots(client, 4, 60, per_student=2) for client in two_copies)
    assert isinstance(first.take("u1"), Slot) and isinstance(second.take("u1"), Slot)
    assert first.take("u1") is Full.STUDENT and second.take("u1") is Full.STUDENT


def test_a_student_at_their_share_is_told_so_even_when_every_slot_is_taken(redis_server):
    """Waiting for their own answer is what lets them ask again, so that is what they are told."""
    slots = AnswerSlots(redis_server(), 1, 60, per_student=1)
    slots.take("u1")
    assert slots.take("u1") is Full.STUDENT and slots.take("u2") is Full.ALL


def test_a_student_s_share_leaves_no_key_behind(redis_server):
    """Each student's share is its own Redis key: gone when their answers are given back, or when they run out."""
    client = redis_server()
    slots = AnswerSlots(client, 2, 0.05, per_student=1)
    slots.give_back(slots.take("u1"))
    slots.take("u2")  # never given back (a crashed copy)
    time.sleep(0.1)
    assert [key for key in client.keys("*") if b":student:" in key] == []


def test_a_share_larger_than_the_slots_is_refused_at_start(redis_server):
    with pytest.raises(ValueError, match="per_student"):
        AnswerSlots(redis_server(), 2, 60, per_student=3)
