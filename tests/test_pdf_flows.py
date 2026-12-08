"""Integration tests: every PDF in tests/fixtures/ (plus a generated one) through every public entry point.

pdf_guru.parse, PDFEngine, the LangChain loader (PDFGuruLoader) and the CLI, each
end to end with a real PDF. Offline.

Scanned pages are read by the OCR backend when RapidOCR is installed. Without it,
those cases are marked NEEDS_OCR, xfail(strict=True): they fail by design, and an
unexpected pass is reported as a failure.
"""

import json

import pytest

import pdf_guru
from pdf_guru import get_engine
from pdf_guru.cli import main as cli

from .cases import cases, known

langchain = pytest.importorskip("pdf_guru.integrations.langchain", reason="needs langchain-core (pdf-guru[langchain])")
PDFGuruLoader = langchain.PDFGuruLoader

LOADER_METADATA_KEYS = {"source", "file_path", "total_pages", "title", "author", "page", "parser"}


# --- PDFEngine and pdf_guru.parse ---------------------------------------------------------------


@pytest.mark.parametrize("fixture", cases())
def test_engine_parses_every_page_in_order(fixture):
    parsed = get_engine().parse(fixture.path.read_bytes(), source=f"https://example.com/{fixture.name}")

    assert parsed.source == f"https://example.com/{fixture.name}"
    assert parsed.info.page_count == fixture.page_count
    assert [page.index for page in parsed.pages] == list(range(fixture.page_count))
    assert all(page.backend for page in parsed.pages)


@pytest.mark.parametrize("fixture", cases())
def test_parse_takes_a_path_or_bytes_alike(fixture):
    from_path = pdf_guru.parse(fixture.path)
    from_bytes = pdf_guru.parse(fixture.path.read_bytes(), source="mine")

    assert from_path.source == str(fixture.path) and from_bytes.source == "mine"
    assert from_path.pages == from_bytes.pages


@pytest.mark.parametrize("fixture", cases(select=lambda f: f.has_text))
def test_markdown_joins_the_pages_with_text_in_order(fixture):
    parsed = pdf_guru.parse(fixture.path)

    with_text = [p.content.strip() for p in parsed.pages if p.content.strip()]
    assert parsed.markdown == "\n\n".join(with_text)


@pytest.mark.parametrize("fixture", cases())
def test_engine_plans_every_page_with_its_type_and_reason(fixture):
    engine = get_engine()
    plans = engine._plan(fixture.path.read_bytes(), fixture.page_count)

    assert [p.index for p in plans] == list(range(fixture.page_count))
    assert all(p.reason for p in plans)
    assert all(engine.registry.get(p.backend) for p in plans)


# --- LangChain loader ----------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", cases())
def test_loader_returns_one_document_per_page_with_metadata(fixture):
    docs = PDFGuruLoader(fixture.path).load()

    assert [d.metadata["page"] for d in docs] == list(range(fixture.page_count))
    for doc in docs:
        assert LOADER_METADATA_KEYS <= doc.metadata.keys()
        assert doc.metadata["source"] == str(fixture.path)
        assert doc.metadata["total_pages"] == fixture.page_count


@pytest.mark.parametrize("fixture", cases())
def test_loader_copies_metadata_into_every_page(fixture):
    docs = PDFGuruLoader(fixture.path, metadata={"origin": "online", "link": "https://example.com/doc.pdf"}).load()

    assert all(d.metadata["origin"] == "online" for d in docs)
    assert all(d.metadata["link"] == "https://example.com/doc.pdf" for d in docs)


@pytest.mark.parametrize("fixture", cases(select=lambda f: f.text_page_count > 0))
def test_loader_reads_every_page_that_has_a_text_layer(fixture):
    docs = PDFGuruLoader(fixture.path).load()

    empty = [d.metadata["page"] for d in docs if not d.page_content.strip()]
    assert empty == list(fixture.pages_left_empty)


@pytest.mark.parametrize(
    "fixture",
    cases(select=lambda f: bool(f.pages_needing_ocr), expect_failure=lambda f: True),
)
def test_loader_reads_text_from_scanned_pages(fixture):
    docs = PDFGuruLoader(fixture.path).load()

    assert all(docs[i].page_content.strip() for i in fixture.pages_needing_ocr)


@pytest.mark.parametrize("fixture", cases(select=lambda f: known(f).title is not None))
def test_loader_reads_the_known_title(fixture):
    docs = PDFGuruLoader(fixture.path).load()

    assert docs[0].metadata["title"] == known(fixture).title


@pytest.mark.parametrize("fixture", cases(select=lambda f: bool(known(f).phrases)))
def test_loader_reads_the_known_text(fixture):
    docs = PDFGuruLoader(fixture.path).load()

    for page, phrase in known(fixture).phrases.items():
        assert phrase in docs[page].page_content, f"page {page} is missing {phrase!r}"


def test_loader_uses_the_engine_it_is_given(tmp_path):
    from .synthetic_pdf import PROSE, build_pdf

    path = tmp_path / "one.pdf"
    path.write_bytes(build_pdf([("Helvetica", PROSE, 10)]))
    engine = pdf_guru.build_engine(pdf_guru.GuruConfig(backends=frozenset({"text"})))

    [doc] = PDFGuruLoader(path, engine=engine).load()
    assert doc.metadata["parser"] == "text" and PROSE in doc.page_content


def test_langchain_vision_model_sends_an_image_message():
    from dataclasses import dataclass

    @dataclass
    class Reply:
        content: object

    class ChatModel:
        def invoke(self, messages):
            self.messages = messages
            return Reply([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])

    chat = ChatModel()
    assert langchain.LangChainVisionModel(chat)(b"\x89PNG", "Read it") == "ab"
    [message] = chat.messages
    image = next(block for block in message.content if block["type"] == "image_url")
    assert image["image_url"]["url"].startswith("data:image/png;base64,")


# --- CLI -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", cases(select=lambda f: f.has_text))
def test_cli_parse_prints_the_markdown(fixture, capsys):
    assert cli(["parse", str(fixture.path)]) == 0
    out, err = capsys.readouterr()

    assert out.strip() == pdf_guru.parse(fixture.path).markdown.strip()
    assert f"{fixture.page_count} pages" in err


@pytest.mark.parametrize("fixture", cases())
def test_cli_parse_json_has_one_line_per_page(fixture, capsys, tmp_path):
    output = tmp_path / "out.jsonl"
    assert cli(["parse", str(fixture.path), "--json", "-o", str(output)]) == 0

    lines = [json.loads(line) for line in output.read_text().splitlines()]
    assert [line["page"] for line in lines] == list(range(1, fixture.page_count + 1))


@pytest.mark.parametrize("fixture", cases())
def test_cli_classify_lists_every_page(fixture, capsys):
    assert cli(["classify", str(fixture.path)]) == 0
    assert len(capsys.readouterr().out.splitlines()) == fixture.page_count


def test_cli_backends_lists_every_backend(capsys):
    assert cli(["backends"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in pdf_guru.BACKEND_NAMES)


def test_cli_missing_file(capsys, tmp_path):
    assert cli(["parse", str(tmp_path / "nope.pdf")]) == 2
