"""The LLM capacity: one number (config.LLM_CALLS_PER_DAY, the calls a day the answering LLM server takes from this
app) that the daily question budget and the answer slots are worked out from, so the two can never disagree.

1. Questions a day = calls a day / 3: a question makes at most 3 calls (a follow-up's rewrite, the query expansion,
   the answer), so the budget can never send more calls than the capacity.
2. Answer slots (questions answered at once) = the fewest that turn away at most 2% of questions in the worst burst
   the day's budget allows: all of it within 30 minutes. With fewer, students get "busy" in that burst; with more,
   the app would ask more of the LLM server at once than the budget ever needs. How many a number of slots turns
   away is the Erlang B formula: the textbook model of a service that refuses what it cannot serve at once (no
   queue), for questions arriving at random, each holding its slot for ANSWER_SECONDS.

3. The embedding can also run out first (config.EMBED_QUESTIONS_PER_MINUTE, measured: loadtest/README.md). Every
   answer embeds its question once, so the slots answer at most slots / ANSWER_SECONDS questions a second, and past
   EMBED_QUESTIONS_PER_MINUTE / 60 x ANSWER_SECONDS slots the embedding is the bottleneck: one slot more adds no answer,
   only one more question waiting at the embedder (the knee of a closed queue: N* = cycle time / time at the
   bottleneck). So the slots are the fewer of the two. With that many, the longest wait at the embedder (every other
   slot's question ahead) is ANSWER_SECONDS, below QUESTION_EMBED_TIMEOUT: the slots no longer let in questions that
   then fail at the embedding timeout.

Today's capacity, 900 calls a day, gives 300 questions a day and 4 slots (loadtest/README.md has the reasoning and
the numbers). A server that takes ten times as much gives 3,000 a day and 18 slots: raise the one setting, not two.
"""

CALLS_PER_QUESTION = 3  # the most one question makes: rewrite (follow-ups only), expansion, answer
ANSWER_SECONDS = 6.5  # how long an answer holds its slot: the slowest BUas traces (loadtest/README.md)
BURST_MINUTES = 30  # the worst burst sized for: the whole day's questions within this many minutes
TURNED_AWAY = 0.02  # the share of questions that may find every slot taken in that burst


def questions_per_day(calls_per_day: int) -> int:
    """The most questions a day that fit in the capacity, even if every one is a follow-up (3 calls)."""
    return calls_per_day // CALLS_PER_QUESTION


def erlang_b(load: float, slots: int) -> float:
    """The share of questions that find all `slots` taken, when on average `load` answers would be running at once
    (questions a second x seconds each). The standard recurrence: B(0) = 1, B(n) = load*B(n-1) / (n + load*B(n-1))."""
    turned_away = 1.0
    for n in range(1, slots + 1):
        turned_away = load * turned_away / (n + load * turned_away)
    return turned_away


def answer_slots(questions_per_day: int) -> int:
    """The fewest answer slots that turn away at most TURNED_AWAY of the questions when the whole day's budget
    arrives within BURST_MINUTES. At least 1."""
    load = questions_per_day / (BURST_MINUTES * 60) * ANSWER_SECONDS
    slots = 1
    while erlang_b(load, slots) > TURNED_AWAY:
        slots += 1
    return slots


def embedding_slots(questions_per_minute: int) -> int:
    """The most answers at once that the embedding keeps up with: its questions a second x ANSWER_SECONDS (point 3
    above). At least 1."""
    return max(1, int(questions_per_minute / 60 * ANSWER_SECONDS))


def slots(llm_slots: int, embed_questions_per_minute: int) -> int:
    """The answer slots: the fewer of what the LLM capacity needs and what the embedding keeps up with."""
    return min(llm_slots, embedding_slots(embed_questions_per_minute))
