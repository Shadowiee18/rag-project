"""The course map: how the course site is organised, read from the site's own structure (no LLM).

  Year > scope (a block, a Year 3 semester, or the year itself) > its pages    from the pages' year/block labels
  Module (one folder in a module section, e.g. 'Study Content/Deep Learning') > its pages      from the folders
  page -uses-> module                                       course_links.py (an LLM picking from the module list)

Why: most pages (the ~320 module pages) carry no year/block label, and which modules a block uses is written only on
the block's own pages. The map records that once, so a module page can inherit the blocks that use it
(inherited_scopes) and the block search can find it from those blocks.

One JSON file behind this small interface; no graph database: a few hundred nodes, every lookup is by id.
At 5M pages: building the structure is one pass over page ids and labels (linear, no LLM, no page text read); the
map grows with the number of folders, not with the text. A graph database (or a table) would replace the JSON file
then, behind the same methods.

Run:  uv run python -m ragapp.course_map build
"""

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ragapp import config
from ragapp.documents import Document


def scope_key(year: str, block: str = "") -> str:
    """('Year2', 'BlockB') -> 'Year2/BlockB'; ('Year2', '') -> 'Year2' (the year's own pages)."""
    return f"{year}/{block}" if block else year


def scopes_of(doc: Document) -> list[str]:
    """The scopes a page's year/block labels put it in. A merged duplicate (cleaning.py) has several:
    'Year1' + 'BlockA BlockB' -> ['Year1/BlockA', 'Year1/BlockB']. A page with no year label has none."""
    years = doc.metadata.get("year", "").split()
    blocks = doc.metadata.get("block", "").split() or [""]
    return [scope_key(year, block) for year in years for block in blocks]


def module_of(doc_id: str, sections: tuple[str, ...] = config.MODULE_SECTIONS) -> str | None:
    """'Study Content/MLOps/MLOps_1/Testing' -> 'Study Content/MLOps' (sub-folders belong to their module).
    The section's own page ('Study Content') and pages outside the module sections belong to no module."""
    parts = doc_id.split("/")
    return "/".join(parts[:2]) if parts[0] in sections and len(parts) >= 2 else None


def index_page(page_ids: list[str]) -> str | None:
    """A folder's own page: the one with the fewest folders in its id, if exactly one has that many."""
    if not page_ids:
        return None
    depth = min(p.count("/") for p in page_ids)
    top = [p for p in page_ids if p.count("/") == depth]
    return top[0] if len(top) == 1 else None


@dataclass
class Scope:
    id: str
    year: str
    block: str  # "" for the year's own pages
    title: str
    index_page: str | None
    pages: list[str]


@dataclass
class Module:
    id: str
    title: str
    index_page: str | None
    pages: list[str]


@dataclass(frozen=True)
class Link:
    """A scope page refers students to a module. quote: the words on the page that say so (course_links.py)."""
    page: str
    module: str
    quote: str = ""


@dataclass
class CourseMap:
    scopes: dict[str, Scope]
    modules: dict[str, Module]
    links: list[Link] = field(default_factory=list)

    def __post_init__(self):
        self._page_scopes: dict[str, list[str]] = {}
        for scope in self.scopes.values():
            for page in scope.pages:
                self._page_scopes.setdefault(page, []).append(scope.id)
        self._page_module = {page: m.id for m in self.modules.values() for page in m.pages}

    def years(self) -> list[str]:
        return sorted({s.year for s in self.scopes.values()})

    def blocks_of(self, year: str) -> list[Scope]:
        """The year's blocks or semesters (not the year's own pages)."""
        return [s for s in self.scopes.values() if s.year == year and s.block]

    def scopes_of_page(self, doc_id: str) -> list[str]:
        return self._page_scopes.get(doc_id, [])

    def module_of_page(self, doc_id: str) -> str | None:
        return self._page_module.get(doc_id)

    def modules_used_by(self, scope_id: str) -> list[str]:
        """The modules any of the scope's pages links to."""
        return sorted({link.module for link in self.links if scope_id in self.scopes_of_page(link.page)})

    def scopes_using(self, module_id: str) -> list[str]:
        """The scopes (blocks, semesters, years) with a page that links to the module."""
        return sorted({s for link in self.links if link.module == module_id for s in self.scopes_of_page(link.page)})

    def inherited_scopes(self, doc_id: str) -> list[str]:
        """The scope labels a module page inherits: every scope that uses its module, plus those scopes' years
        (so a year-wide search finds it too). [] for pages outside a module or of a module no scope uses.
        Only for widening the block search; the normal search never filters on it."""
        module = self.module_of_page(doc_id)
        if module is None:
            return []
        scopes = self.scopes_using(module)
        return sorted(set(scopes) | {self.scopes[s].year for s in scopes})

    def to_json(self) -> dict:
        return {"scopes": {k: asdict(v) for k, v in self.scopes.items()},
                "modules": {k: asdict(v) for k, v in self.modules.items()},
                "links": [asdict(link) for link in self.links]}

    @classmethod
    def from_json(cls, data: dict) -> "CourseMap":
        return cls(scopes={k: Scope(**v) for k, v in data["scopes"].items()},
                   modules={k: Module(**v) for k, v in data["modules"].items()},
                   links=[Link(**link) for link in data.get("links", [])])

    def save(self, path: Path = config.COURSE_MAP_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = config.COURSE_MAP_PATH) -> "CourseMap":
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))


def build_structure(docs: list[Document], sections: tuple[str, ...] = config.MODULE_SECTIONS) -> CourseMap:
    """Scopes from the pages' year/block labels, modules from the module sections' folders. No links yet."""
    titles = {d.id: d.metadata.get("title", "") for d in docs}

    scope_pages: dict[str, list[str]] = {}
    for doc in docs:
        for key in scopes_of(doc):
            scope_pages.setdefault(key, []).append(doc.id)
    scopes = {}
    for key, pages in sorted(scope_pages.items()):
        year, _, block = key.partition("/")
        top = index_page(pages)
        scopes[key] = Scope(key, year, block, titles[top] if top else key, top, sorted(pages))

    module_pages: dict[str, list[str]] = {}
    for doc in docs:
        module = module_of(doc.id, sections)
        if module:
            module_pages.setdefault(module, []).append(doc.id)
    modules = {}
    for key, pages in sorted(module_pages.items()):
        # The module's own page is the folder itself ('Study Content/MLOps II'), when the site has one.
        top = key if key in pages else None
        modules[key] = Module(key, titles[top] if top else key.split("/", 1)[1], top, sorted(pages))
    return CourseMap(scopes, modules)


def load_or_empty(path: Path = config.COURSE_MAP_PATH) -> CourseMap:
    """The saved course map, or an empty one (no inherited labels) when it has not been built."""
    return CourseMap.load(path) if path.exists() else CourseMap({}, {})


def main(argv: list[str]) -> None:
    from ragapp.ingest import load_corpus  # the cleaned pages, the same ids the index uses

    if argv[:1] != ["build"]:
        sys.exit(__doc__)
    old_links = load_or_empty().links  # keep the LLM links when only the structure is rebuilt
    course_map = build_structure(load_corpus())
    course_map.links = [link for link in old_links if link.module in course_map.modules
                        and course_map.scopes_of_page(link.page)]
    course_map.save()
    in_modules = sum(len(m.pages) for m in course_map.modules.values())
    print(f"{len(course_map.years())} years, {len(course_map.scopes)} scopes "
          f"({sum(1 for s in course_map.scopes.values() if s.block)} blocks/semesters), "
          f"{len(course_map.modules)} modules holding {in_modules} pages, {len(course_map.links)} links "
          f"-> {config.COURSE_MAP_PATH.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
