"""The course map's structure (course_map.py): scopes from the pages' labels, modules from the folders, and the labels
module pages inherit from links. Made-up pages; no course data, LLM or Qdrant needed."""

from ragapp.course_map import CourseMap, Link, build_structure, index_page, module_of, scopes_of
from ragapp.documents import Document

SECTIONS = ("Study Content", "study-content")


def page(doc_id: str, year: str = "", block: str = "", title: str = "") -> Document:
    return Document(id=doc_id, text="x" * 300, source=f"https://example.org/{doc_id}",
                    metadata={"year": year, "block": block, "title": title or doc_id.rsplit("/", 1)[-1]})


SITE = [
    page("Year1", "Year1"),
    page("Year1/BlockA", "Year1", "BlockA"),
    page("Year1/BlockA/DataLabTasks", "Year1", "BlockA"),
    page("Year1/BlockA/Attendance", "Year1", "BlockA BlockB"),  # a merged duplicate (cleaning.py)
    page("Year1/BlockB", "Year1", "BlockB"),
    page("Year2/BlockB", "Year2", "BlockB"),
    page("Year3/Semester1", "Year3", "Semester1"),
    page("Year3/Semester1/SomeProjectBrief", "Year3", "Semester1"),
    page("Study Content"),
    page("Study Content/MLOps II", title="MLOps II"),
    page("Study Content/MLOps II/1. Introduction"),
    page("Study Content/MLOps/MLOps_1/Testing"),
    page("study-content/programming/001-variables"),
    page("General/VPNAccess"),
]


def test_scopes_come_from_the_labels_and_a_merged_page_is_in_each_of_its_blocks():
    assert scopes_of(SITE[0]) == ["Year1"]
    assert scopes_of(SITE[3]) == ["Year1/BlockA", "Year1/BlockB"]
    assert scopes_of(SITE[-1]) == []


def test_module_is_the_first_folder_under_a_module_section():
    assert module_of("Study Content/MLOps/MLOps_1/Testing", SECTIONS) == "Study Content/MLOps"
    assert module_of("study-content/programming/001-variables", SECTIONS) == "study-content/programming"
    assert module_of("Study Content/MLOps II", SECTIONS) == "Study Content/MLOps II"
    assert module_of("Study Content", SECTIONS) is None  # the section's own page
    assert module_of("General/VPNAccess", SECTIONS) is None


def test_index_page_is_the_single_shallowest_page():
    assert index_page(["Year1/BlockA/DataLabTasks", "Year1/BlockA"]) == "Year1/BlockA"
    assert index_page(["Year1/BlockA/X", "Year1/BlockA/Y"]) is None  # no single folder page
    assert index_page([]) is None


def test_build_structure():
    cm = build_structure(SITE, SECTIONS)
    assert cm.years() == ["Year1", "Year2", "Year3"]
    assert sorted(cm.scopes) == ["Year1", "Year1/BlockA", "Year1/BlockB", "Year2/BlockB", "Year3/Semester1"]
    assert [s.id for s in cm.blocks_of("Year1")] == ["Year1/BlockA", "Year1/BlockB"]
    semester = cm.scopes["Year3/Semester1"]
    assert semester.index_page == "Year3/Semester1"
    assert semester.pages == ["Year3/Semester1", "Year3/Semester1/SomeProjectBrief"]
    assert "Year1/BlockA/Attendance" in cm.scopes["Year1/BlockB"].pages
    assert sorted(cm.modules) == ["Study Content/MLOps", "Study Content/MLOps II", "study-content/programming"]
    mlops2 = cm.modules["Study Content/MLOps II"]
    assert (mlops2.title, mlops2.index_page) == ("MLOps II", "Study Content/MLOps II")
    assert cm.modules["Study Content/MLOps"].title == "MLOps"  # no folder page: the folder's name
    assert cm.links == []


def test_module_pages_inherit_the_scopes_that_link_to_their_module_and_their_years():
    cm = build_structure(SITE, SECTIONS)
    cm.links = [Link("Year1/BlockA/DataLabTasks", "Study Content/MLOps II", "see MLOps II"),
                Link("Year2/BlockB", "Study Content/MLOps II"),
                Link("Year1/BlockA/Attendance", "study-content/programming")]
    assert cm.modules_used_by("Year1/BlockA") == ["Study Content/MLOps II", "study-content/programming"]
    assert cm.scopes_using("Study Content/MLOps II") == ["Year1/BlockA", "Year2/BlockB"]
    # every page of the module inherits, not only the module's own page
    assert cm.inherited_scopes("Study Content/MLOps II/1. Introduction") == [
        "Year1", "Year1/BlockA", "Year2", "Year2/BlockB"]
    assert cm.inherited_scopes("study-content/programming/001-variables") == ["Year1", "Year1/BlockA",
                                                                              "Year1/BlockB"]
    assert cm.inherited_scopes("Study Content/MLOps/MLOps_1/Testing") == []  # no block uses it
    assert cm.inherited_scopes("Year2/BlockB") == []  # a block's own page keeps its own labels only
    assert cm.inherited_scopes("not/a/page") == []


def test_round_trip_through_json(tmp_path):
    cm = build_structure(SITE, SECTIONS)
    cm.links = [Link("Year2/BlockB", "Study Content/MLOps II", "quote")]
    path = tmp_path / "course_map.json"
    cm.save(path)
    again = CourseMap.load(path)
    assert again.to_json() == cm.to_json()
    assert again.inherited_scopes("Study Content/MLOps II") == ["Year2", "Year2/BlockB"]
