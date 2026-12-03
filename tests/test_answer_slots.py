"""Answer slots (answer_slots.py): in this process's memory, or in Redis shared by several API copies."""

import time

import fakeredis
import pytest

from ragapp.answer_slots import MemorySlots, RedisSlots


@pytest.fixture
def two_copies():
    """Two clients on one fake Redis server stand for two copies of the API behind a load balancer."""
    server = fakeredis.FakeServer()
    return fakeredis.FakeRedis(server=server), fakeredis.FakeRedis(server=server)


@pytest.mark.parametrize("make", [lambda: MemorySlots(2), lambda: RedisSlots(fakeredis.FakeRedis(), 2, 60)])
def test_a_slot_given_back_can_be_taken_again(make):
    slots = make()
    first, second = slots.take(), slots.take()
    assert first and second
    assert slots.take() is None  # both slots are taken
    slots.give_back(first)
    assert slots.take()


def test_two_api_copies_share_the_answer_slots(two_copies):
    first, second = (RedisSlots(client, 2, 60) for client in two_copies)
    taken = first.take()
    assert taken and second.take()
    assert first.take() is None and second.take() is None
    first.give_back(taken)
    assert second.take()


def test_a_slot_a_crashed_copy_never_gave_back_frees_itself():
    """A copy that stops mid-answer (crash, killed container) never calls give_back: its slot must not stay taken."""
    client = fakeredis.FakeRedis()
    RedisSlots(client, 1, 0.05).take()  # this copy then crashes
    restarted = RedisSlots(client, 1, 0.05)
    assert restarted.take() is None
    time.sleep(0.1)
    assert restarted.take()


def test_giving_back_one_slot_leaves_the_others_taken():
    slots = RedisSlots(fakeredis.FakeRedis(), 2, 60)
    first, _ = slots.take(), slots.take()
    slots.give_back(first)
    slots.give_back(first)  # twice (a retry): still only one slot comes free
    assert slots.take() and slots.take() is None
