import pytest

from ragapp import config, ingest
from ragapp.chunking import chunk_text
from ragapp.ingest import chunk_header, heading_path, label, with_headings
from ragapp.retrieve import year_block_in_question


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What are the DataLab tasks in Year 2 Block B?", ("Year2", ["BlockB"])),
        ("year2 block a deadline", ("Year2", ["BlockA"])),
        ("Y2B datalab tasks", ("Year2", ["BlockB"])),
        ("I'm a first-year student. How late can I be?", ("Year1", [])),
        ("In second year Block A, which emotions?", ("Year2", ["BlockA"])),
        ("Year 3 semester 1 grades", ("Year3", ["Semester1"])),
        ("What is overfitting?", ("", [])),
        ("Which block covers Docker?", ("", [])),
        ("Block C final submission", ("", ["BlockC"])),
        # the bug the eval found: questions that name two blocks
        ("Which textbooks are used in Year 2 Block A and Year 2 Block B?", ("Year2", ["BlockA", "BlockB"])),
        ("In Year 2, when is the Block C deadline, and when are the Block D deliverables due?", ("Year2", ["BlockC", "BlockD"])),
    ],
)
def test_year_block_in_question(question, expected):
    assert year_block_in_question(question) == expected


def test_label_splits_merged_blocks_into_a_list():
    assert label("BlockA BlockB") == ["BlockA", "BlockB"]
    assert label("BlockB") == "BlockB"
    assert label("") == ""


def test_chunk_header_uses_readable_path_and_title():
    assert chunk_header("Year2/BlockB/DataLab Tasks", "DataLab Tasks") == "Year 2 · Block B · DataLab Tasks"
    assert chunk_header("Year3/Semester1", "Semester1") == "Year 3 · Semester1"
    assert (
        chunk_header("Study Content/Deep Learning/3. Improving Model Performance", "Improving Model Performance")
        == "Study Content · Deep Learning · Improving Model Performance"
    )


PAGE = "# DataLab Tasks\n\nintro\n\n## Task 11: RL Controller\n\n### Deliverables\n\nslides\n\n## Task 12\n\nmore ### not a heading\n"


def test_heading_path_follows_the_page_structure():
    assert heading_path(PAGE, PAGE.index("intro")) == ["DataLab Tasks"]
    assert heading_path(PAGE, PAGE.index("slides")) == ["DataLab Tasks", "Task 11: RL Controller", "Deliverables"]
    assert heading_path(PAGE, PAGE.index("more")) == ["DataLab Tasks", "Task 12"]  # a new ## closes the ### before it
    assert heading_path("no headings here", 5) == []
    assert heading_path(PAGE, 0) == []


def test_comments_inside_code_blocks_are_not_headings():
    page = "## Task 11\n\n```python\n# Two robots\nx = 1\n```\n\nafter the code"
    assert heading_path(page, page.index("after")) == ["Task 11"]
    assert heading_path(page, page.index("x = 1")) == ["Task 11"]
    unclosed = "## Task 11\n\n```python\n# a comment\n"
    assert heading_path(unclosed, len(unclosed)) == ["Task 11"]


def test_heading_path_leaves_out_the_page_title_and_caps_long_headings():
    header = "Year 2 · Block B · DataLab Tasks"
    assert with_headings(header, "DataLab Tasks", ["DataLab Tasks", "Task 11"]) == header + " › Task 11"
    assert with_headings(header, "DataLab Tasks", []) == header
    assert len(heading_path("## " + "x" * 200 + "\n\ntext", 205)[0]) == ingest.MAX_HEADING


def test_chunks_get_the_heading_path_only_with_the_switch(monkeypatch):
    doc = type("Doc", (), {"id": "Year2/BlockB/DataLab Tasks", "text": PAGE + "z" * 3000, "source": "",
                           "metadata": {"title": "DataLab Tasks"}})
    monkeypatch.setattr(ingest, "load_corpus", lambda: [doc])
    monkeypatch.setattr(config, "CHUNK_HEADERS", True)
    monkeypatch.setattr(config, "CHUNK_HEADINGS", False)
    assert [c["text"].split("\n\n")[0] for c in ingest.build_chunks()][1] == "Year 2 · Block B · DataLab Tasks"
    monkeypatch.setattr(config, "CHUNK_HEADINGS", True)
    first_lines = [c["text"].split("\n\n")[0] for c in ingest.build_chunks()]
    assert first_lines[0] == "Year 2 · Block B · DataLab Tasks"  # chunk 0 starts before any heading
    assert first_lines[1] == "Year 2 · Block B · DataLab Tasks › Task 12"  # chunk 1 starts in the long Task 12 section
    assert len(first_lines) == len(chunk_text(doc.text, config.CHUNK_SIZE, config.CHUNK_OVERLAP))
