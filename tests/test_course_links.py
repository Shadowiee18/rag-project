"""The course map's LLM link step (course_links.py) with fake labellers: windows, the module menu, reply checking,
resumable labelling, agreement and the third labeller's vote. No LLM, Qdrant or course data needed."""

import json
import re

import pytest

import ragapp.course_links as cl
from ragapp.course_map import build_structure
from ragapp.documents import Document

SECTIONS = ("Study Content",)


def page(doc_id, text, year="", block=""):
    return Document(id=doc_id, text=text, source="https://example.org/" + doc_id,
                    metadata={"year": year, "block": block, "title": doc_id.rsplit("/", 1)[-1]})


DOCS = [
    page("Year2/BlockB", "Week 1: study the Deep Learning module.\n\nWeek 2: MLOps II, chapter 3.", "Year2", "BlockB"),
    page("Year2/BlockC", "Read the NLP module this block. We value deep learning skills.", "Year2", "BlockC"),
    page("Study Content/Deep Learning", "x" * 300),
    page("Study Content/MLOps II", "x" * 300),
    page("Study Content/NLP", "x" * 300),
]


@pytest.fixture
def course_map(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "LABELS_DIR", tmp_path / "labels")
    return build_structure(DOCS, SECTIONS)


def labeller(answers: dict[str, list[str]]):
    """A fake LLM: for each page title in the prompt, picks these module folders, quoting the module name."""
    calls = []

    def invoke(prompt: str) -> str:
        calls.append(prompt)
        title = re.search(r'Its title: "([^"]*)"', prompt).group(1)
        codes = dict(re.findall(r"^(M\d\d): .*\(folder Study Content/([^;]*);", prompt, re.MULTILINE))
        by_name = {name: code for code, name in codes.items()}
        return json.dumps({"modules": [{"code": by_name[m], "quote": m} for m in answers.get(title, [])]})

    invoke.calls = calls
    return invoke


def test_windows_cut_between_paragraphs_and_inside_a_too_long_one():
    text = "a" * 40 + "\n\n" + "b" * 40 + "\n\n" + "c" * 130
    parts = cl.windows(text, size=100)
    assert parts == ["a" * 40 + "\n\n" + "b" * 40, "c" * 100, "c" * 30]
    assert cl.windows("short", size=100) == ["short"]


def test_each_labeller_gets_its_own_order_and_codes(course_map):
    titles = {d.id: d.metadata["title"] for d in DOCS}
    first = cl.module_menu(course_map, titles, seed="A")
    second = cl.module_menu(course_map, titles, seed="B")
    assert sorted(m for _, m, _ in first) == sorted(course_map.modules)
    assert [c for c, _, _ in first] == ["M01", "M02", "M03"]
    assert cl.module_menu(course_map, titles, seed="A") == first  # repeatable
    assert any(cl.module_menu(course_map, titles, seed=s) != first for s in "BCDEFG")


def test_parse_reply_keeps_only_listed_codes_and_checks_the_quote():
    codes = {"M01": "Study Content/Deep Learning", "M02": "Study Content/NLP"}
    text = "Week 1: study the Deep   Learning module."
    reply = '```json\n{"modules": [{"code": "M01", "quote": "deep learning module"}, {"code": "M09", "quote": "x"},' \
            ' {"code": "M02", "quote": "made up"}, {"code": "M01", "quote": "again"}]}\n```'
    picks, errors = cl.parse_reply(reply, codes, text)
    assert picks == [{"module": "Study Content/Deep Learning", "quote": "deep learning module", "found": True},
                     {"module": "Study Content/NLP", "quote": "made up", "found": False}]
    assert errors == ["not a module code: 'M09'"]
    assert cl.parse_reply("no json here", codes, text) == ([], ["reply is not the asked JSON"])
    assert cl.parse_reply('{"modules": "M01"}', codes, text)[1] == ["reply is not the asked JSON"]


def test_label_reads_only_scope_pages_and_resumes(course_map):
    docs = {d.id: d for d in DOCS}
    fake = labeller({"BlockB": ["Deep Learning", "MLOps II"], "BlockC": ["NLP"]})
    assert cl.label("A", "fake", "m", course_map, docs, invoke=fake) == 2
    assert all("Study Content/Deep Learning\n" not in p for p in fake.calls)
    assert 'Its title: "BlockB"' in fake.calls[0] and "Year 2 Block B" in fake.calls[0]
    assert cl.label("A", "fake", "m", course_map, docs, invoke=fake) == 0  # answered already: no new calls
    uses, complete = cl.decisions(cl.read_rows("A"))
    assert complete == {"Year2/BlockB", "Year2/BlockC"}
    assert uses == {"Year2/BlockB": {"Study Content/Deep Learning": "Deep Learning",
                                     "Study Content/MLOps II": "MLOps II"},
                    "Year2/BlockC": {"Study Content/NLP": "NLP"}}


def test_a_page_with_an_unanswered_part_is_not_compared():
    rows = [{"page": "P", "part": 1, "parts": 2, "errors": [],
             "picks": [{"module": "M", "quote": "q", "found": True}]}]
    assert cl.decisions(rows) == ({"P": {"M": "q"}}, set())


def test_a_bare_list_reply_is_read_but_broken_json_is_not():
    codes = {"M01": "Study Content/NLP"}
    assert cl.parse_reply('[{"code": "M01", "quote": "NLP"}]', codes, "the NLP module")[0][0]["found"]
    assert cl.parse_reply('{"modules": [{"code": "M01", quote": "NLP"}]}', codes, "NLP") == ([], [cl.NOT_JSON])


def test_an_unreadable_reply_is_asked_again_and_does_not_count_as_answered(course_map):
    docs = {d.id: d for d in DOCS}
    replies = iter(["not json", '{"modules": []}', '{"modules": []}'])
    cl.label("A", "fake", "m", course_map, docs, invoke=lambda prompt: next(replies))
    assert cl.decisions(cl.read_rows("A"))[1] == {"Year2/BlockC"}  # Block B's only part is unanswered
    assert cl.label("A", "fake", "m", course_map, docs, invoke=lambda prompt: next(replies)) == 1  # asked again
    assert cl.decisions(cl.read_rows("A"))[1] == {"Year2/BlockB", "Year2/BlockC"}


def test_compare_counts_and_kappa():
    a = {"p1": {"m1", "m2"}, "p2": set()}
    b = {"p1": {"m1"}, "p2": {"m2"}}
    report = cl.compare(a, b, ["p1", "p2"], ["m1", "m2"])
    assert (report["both"], report["first_only"], report["second_only"], report["neither"]) == (1, 1, 1, 1)
    assert report["positive_agreement"] == 0.5
    assert report["kappa"] == 0.0  # 2 of 4 agree, which is what chance gives here
    same = cl.compare(a, a, ["p1", "p2"], ["m1", "m2"])
    assert same["kappa"] == 1.0 and same["positive_agreement"] == 1.0


def test_agreed_links_plus_the_third_labellers_votes_on_disputes(course_map):
    docs = {d.id: d for d in DOCS}
    # B also takes the plain phrase "deep learning" on Block C as the module; A does not.
    cl.label("A", "fake", "m", course_map, docs, invoke=labeller({"BlockB": ["Deep Learning", "MLOps II"],
                                                                   "BlockC": ["NLP"]}))
    cl.label("B", "fake", "m", course_map, docs, invoke=labeller({"BlockB": ["Deep Learning", "MLOps II"],
                                                                   "BlockC": ["NLP", "Deep Learning"]}))
    assert cl.disputed_pages("A", "B") == {"Year2/BlockC"}
    links, open_pairs = cl.final_links("A", "B", None)
    assert open_pairs == 1 and len(links) == 3
    third = labeller({"BlockC": ["NLP"]})
    cl.label("C", "fake", "m", course_map, docs, only_pages=cl.disputed_pages("A", "B"), invoke=third)
    assert len(third.calls) == 1  # only the disputed page
    links, open_pairs = cl.final_links("A", "B", "C")
    assert open_pairs == 0
    assert sorted((link.page, link.module) for link in links) == [
        ("Year2/BlockB", "Study Content/Deep Learning"), ("Year2/BlockB", "Study Content/MLOps II"),
        ("Year2/BlockC", "Study Content/NLP")]
    report = cl.agreement("A", "B", course_map)
    assert report["pages_compared"] == 2
    assert report["per_page"]["second_only"] == 1
    assert report["per_scope"]["both"] == 3


def test_audit_samples_kept_and_dropped_links_and_reports_disagreement(course_map):
    docs = {d.id: d for d in DOCS}
    cl.label("A", "fake", "m", course_map, docs, invoke=labeller({"BlockB": ["Deep Learning", "MLOps II"],
                                                                   "BlockC": ["NLP"]}))
    cl.label("B", "fake", "m", course_map, docs, invoke=labeller({"BlockB": ["Deep Learning", "MLOps II"],
                                                                   "BlockC": ["NLP", "Deep Learning"]}))
    cl.label("C", "fake", "m", course_map, docs, only_pages={"Year2/BlockC"}, invoke=labeller({"BlockC": ["NLP"]}))
    course_map.links = cl.final_links("A", "B", "C")[0]
    items, populations = cl.audit_sample(course_map, ["A", "B", "C"], kept_n=10, dropped_n=10)
    assert populations == {"kept": 3, "dropped": 1}
    assert sorted((i["kind"], i["page"], i["module"].split("/")[1]) for i in items) == [
        ("dropped", "Year2/BlockC", "Deep Learning"), ("kept", "Year2/BlockB", "Deep Learning"),
        ("kept", "Year2/BlockB", "MLOps II"), ("kept", "Year2/BlockC", "NLP")]
    prompt = cl.audit_prompt(items[0], course_map, docs)
    assert "kept" not in prompt and "dropped" not in prompt  # the auditor is never told the vote

    def auditor(prompt):  # says no to MLOps II on Block B, yes to everything else
        return '{"verdict": "no", "reason": "x"}' if "folder Study Content/MLOps II" in prompt \
            else '{"verdict": "yes", "reason": "y"}'

    assert cl.audit("G", "fake", "g", items, course_map, docs, invoke=auditor) == 4
    assert cl.audit("G", "fake", "g", items, course_map, docs, invoke=auditor) == 0  # resumes
    report = cl.audit_report(cl.read_rows("audit_G"), populations)
    assert report["kept"] | {"ci95": None} == {"population": 3, "sampled": 3, "unreadable": 0,
                                              "auditor_disagrees": 1, "rate": 0.333, "ci95": None}
    assert report["dropped"]["auditor_disagrees"] == 1  # the dropped Deep Learning: the auditor says it is a link


def test_parse_verdict_and_wilson():
    assert cl.parse_verdict('```json\n{"verdict": "No", "reason": "a topic word"}\n```') == ("no", "a topic word")
    assert cl.parse_verdict("yes")[0] is None
    assert cl.parse_verdict('{"verdict": "yes", "reason": "it schedules "Task 1" in week 1"}') == ("yes", "")
    low, high = cl.wilson(8, 100)
    assert 0.04 < low < 0.05 and 0.14 < high < 0.16  # 8% of 100: roughly 4% to 15%
    assert cl.wilson(0, 0) == (0.0, 1.0)


class FakeStatusError(Exception):
    def __init__(self, status):
        self.response = type("Response", (), {"status_code": status})()


def test_with_retries_waits_out_temporary_errors_and_raises_the_rest():
    answers = iter([FakeStatusError(404), FakeStatusError(502), "ok"])

    def call():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert cl.with_retries(call, wait=0) == "ok"
    with pytest.raises(FakeStatusError):  # a bad key is not temporary: raised at once
        cl.with_retries(lambda: (_ for _ in ()).throw(FakeStatusError(401)), wait=0)
    with pytest.raises(FakeStatusError):  # still failing after the last try: raised
        cl.with_retries(lambda: (_ for _ in ()).throw(FakeStatusError(404)), tries=2, wait=0)


def test_verify_keeps_only_links_the_verifier_says_yes_to_and_reuses_audit_answers(course_map):
    docs = {d.id: d for d in DOCS}
    both = {"BlockB": ["Deep Learning", "MLOps II"], "BlockC": ["NLP"]}
    cl.label("A", "fake", "m", course_map, docs, invoke=labeller(both))
    cl.label("B", "fake", "m", course_map, docs, invoke=labeller(both))
    course_map.links = cl.final_links("A", "B", None)[0]
    calls = []

    def verifier(prompt):
        calls.append(prompt)
        return '{"verdict": "no"}' if "folder Study Content/MLOps II" in prompt else '{"verdict": "yes"}'

    items, _ = cl.audit_sample(course_map, ["A", "B"], kept_n=1, dropped_n=0)  # an earlier audit of one link
    cl.audit("G", "fake", "g", items, course_map, docs, invoke=verifier)
    kept, stats = cl.verify("G", "fake", "g", course_map, docs, ["A", "B"], invoke=verifier)
    assert len(calls) == 3  # the audited link was not asked again
    assert sorted(link.module.split("/")[1] for link in kept) == ["Deep Learning", "NLP"]
    assert stats == {"verifier": "g", "links_before": 3, "links_after": 2, "rejected": 1, "unanswered_kept": 0}
