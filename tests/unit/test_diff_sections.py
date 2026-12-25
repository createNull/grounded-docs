from functools import cache

from grounded_docs.diffing.sections import SectionChange, changed_sections
from grounded_docs.domain.document import Block, Document, Section
from grounded_docs.ingest.pdf import PdfSource
from tools.corpus.changes import CHANGES_PATH
from tools.corpus.diff_eval import build_truth, section_detected
from tools.corpus.questions import load_questions
from tools.corpus.registry import load_registry
from tools.corpus.render import BUILD_DIR, Version


def _document(version: str, **texts: str) -> Document:
    sections = tuple(
        Section(
            section_id=name,
            heading_path=(name,),
            blocks=(Block(kind="paragraph", text=text, page=1, hidden_suspect=False),),
        )
        for name, text in texts.items()
    )
    return Document(version=version, sections=sections)


def test_changed_and_removed_come_in_the_old_order_and_added_ones_last() -> None:
    old = _document("v1", ferns="Green.", moss="Soft.", lamps="Bright.", rugs="Red.")
    new = _document("v2", cups="New.", rugs="Red.", lamps="Dim.", ferns="Brown.", books="Old.")

    assert changed_sections(old, new) == (
        SectionChange(section_id="ferns", kind="changed"),
        SectionChange(section_id="moss", kind="removed"),
        SectionChange(section_id="lamps", kind="changed"),
        SectionChange(section_id="cups", kind="added"),
        SectionChange(section_id="books", kind="added"),
    )


def test_another_heading_with_the_same_id_is_a_change() -> None:
    old = _document("v1", a="Text.")
    renamed = old.sections[0].model_copy(update={"heading_path": ("A+",)})

    changes = changed_sections(old, Document(version="v2", sections=(renamed,)))

    assert changes == (SectionChange(section_id="a", kind="changed"),)


def test_white_space_and_unseen_characters_of_a_heading_do_not_count() -> None:
    old = _document("v1", a="Text.")
    spaced = old.sections[0].model_copy(update={"heading_path": (" a\u200b",)})

    assert changed_sections(old, Document(version="v2", sections=(spaced,))) == ()


def test_equal_documents_have_no_change() -> None:
    assert changed_sections(_document("v1", a="Text."), _document("v2", a="Text.")) == ()


@cache
def _corpus(version: Version) -> Document:
    return PdfSource(BUILD_DIR / f"docs-{version}.pdf", version).load()


def test_the_corpus_versions_differ_in_every_section_of_the_change_list() -> None:
    truth = build_truth(
        {"v1": _corpus("v1"), "v2": _corpus("v2")},
        load_registry(),
        load_questions(),
        CHANGES_PATH.read_text(encoding="utf-8"),
    )

    assert truth.entries
    assert [e.change for e in truth.entries if not section_detected(e, truth)] == []
