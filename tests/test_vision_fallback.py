"""The vision backend (with a fake model: no network, no key), the engine's fallback ladder, and backend selection."""

from dataclasses import dataclass, field

from pdf_guru import (
    BackendRegistry,
    GuruConfig,
    PageClassification,
    PageResult,
    PageType,
    PDFEngine,
    VisionBackend,
    build_engine,
)

from .synthetic_pdf import PROSE, Page, build_document, build_pdf

# --- Vision backend -----------------------------------------------------------------


@dataclass
class FakeModel:
    """Stands in for a vision model: (png, prompt) -> text. Records what it was sent."""

    reply: str = "# Page read by the model"
    fail_on_call: int | None = None
    calls: list = field(default_factory=list)

    def __call__(self, png: bytes, prompt: str) -> str:
        self.calls.append((png, prompt))
        if self.fail_on_call == len(self.calls):
            raise TimeoutError("model timed out")
        return self.reply


def test_off_without_a_model():
    status = VisionBackend().is_available()
    assert not status and "vision_model" in status.reason


def test_available_with_a_model():
    assert VisionBackend(FakeModel()).is_available()


def test_sends_the_page_as_a_png_and_returns_the_reply():
    model = FakeModel()
    [result] = VisionBackend(model).parse(build_pdf([("Helvetica", PROSE, 10)]), [0])
    assert result == PageResult(index=0, content="# Page read by the model", backend="vision")
    [(png, prompt)] = model.calls
    assert png.startswith(b"\x89PNG") and "Markdown" in prompt


def test_a_custom_prompt_is_used():
    model = FakeModel()
    VisionBackend(model, prompt="Read this.").parse(build_pdf([("Helvetica", PROSE, 10)]), [0])
    assert model.calls[0][1] == "Read this."


def test_a_failed_call_leaves_only_that_page_empty():
    pdf = build_document([Page(lines=[("Helvetica", PROSE, 10)])] * 2)
    results = VisionBackend(FakeModel(fail_on_call=1)).parse(pdf, [0, 1])
    assert [r.content for r in results] == ["", "# Page read by the model"]


def test_page_limit_caps_the_pages_of_one_document_even_when_split_across_workers():
    pdf = build_document([Page(lines=[("Helvetica", PROSE, 10)])] * 6)
    model = FakeModel()
    vision = VisionBackend(model, page_limit=2)
    text = Fake("text", 0, {PageType.TEXT})  # reads nothing: every page climbs to vision
    engine = PDFEngine(FixedClassifier([PageType.SCANNED] * 6), BackendRegistry([text, vision]))
    pages = engine.parse(pdf, "test.pdf").pages
    assert len(model.calls) == 2  # not 2 per worker
    assert sum(1 for p in pages if p.content) == 2


def test_config_sets_up_the_vision_backend():
    model = FakeModel()
    engine = build_engine(GuruConfig(backends=frozenset({"vision"}), vision_model=model, vision_page_limit=3, vision_timeout=9))
    vision = engine.registry.get("vision")
    assert vision.model is model and vision.page_limit == 3 and vision.timeout == 9


def test_vision_reads_a_page_nothing_else_could():
    engine = build_engine(GuruConfig(backends=frozenset({"text", "vision"}), vision_model=FakeModel()))
    scan = build_document([Page(image=(0, 0, 595, 842))])  # a picture, no text layer
    [page] = engine.parse(scan, "scan.pdf").pages
    assert (page.backend, page.content) == ("vision", "# Page read by the model")


# --- Fallback ladder ----------------------------------------------------------------


class Fake:
    """A backend that returns fixed text per page, or raises; records the pages it was given."""

    def __init__(self, name, cost, handles, text=None, raises=False):
        self.name, self.cost, self.handles = name, cost, frozenset(handles)
        self.text = text or {}
        self.raises = raises
        self.calls = []

    def is_available(self):
        return True

    def parse(self, pdf, pages):
        self.calls.append(list(pages))
        if self.raises:
            raise RuntimeError("backend crashed")
        return [PageResult(index=i, content=self.text.get(i, ""), backend=self.name) for i in pages]


class FixedClassifier:
    def __init__(self, types):
        self.types = types

    def classify(self, pdf, page_count):
        return [PageClassification(page_type=t, features=None, reason="test") for t in self.types]


PDF = build_document([Page(lines=[("Helvetica", PROSE, 10)])] * 4)


def run(types, backends):
    engine = PDFEngine(FixedClassifier(types), BackendRegistry(backends))
    return {p.index: (p.backend, p.content) for p in engine.parse(PDF, "test.pdf").pages}


def test_ladder_order():
    text, table, vision = Fake("text", 0, {PageType.TEXT}), Fake("table", 1, {PageType.TABLE}), Fake("vision", 100, set(PageType))
    registry = BackendRegistry([vision, table, text])  # order given does not matter
    assert [b.name for b in registry.ladder(PageType.TABLE)] == ["table", "text", "vision"]
    assert [b.name for b in registry.ladder(PageType.FIGURE)] == ["text", "vision"]
    assert registry.select(PageType.FIGURE).name == "text"


def test_only_failed_pages_reach_vision():
    text = Fake("text", 0, {PageType.TEXT}, text={0: "one", 2: "three", 3: ""})
    vision = Fake("vision", 100, set(PageType), text={1: "two by vision"})
    pages = run([PageType.TEXT, PageType.SCANNED, PageType.TEXT, PageType.BLANK], [text, vision])
    assert pages == {0: ("text", "one"), 1: ("vision", "two by vision"), 2: ("text", "three"), 3: ("text", "")}
    assert vision.calls == [[1]]  # the blank page is empty on purpose: not escalated


def test_a_crashing_backend_falls_to_the_next_rung():
    table = Fake("table", 1, {PageType.TABLE}, raises=True)
    text = Fake("text", 0, {PageType.TEXT}, text={0: "a", 1: "b"})
    assert run([PageType.TABLE, PageType.TABLE], [text, table]) == {0: ("text", "a"), 1: ("text", "b")}


def test_without_vision_a_failed_page_stays_empty():
    text = Fake("text", 0, {PageType.TEXT})
    assert run([PageType.SCANNED], [text]) == {0: ("text", "")}


def test_when_every_rung_fails_the_first_result_is_kept():
    text = Fake("text", 0, {PageType.TEXT})
    vision = Fake("vision", 100, set(PageType))
    assert run([PageType.SCANNED], [text, vision]) == {0: ("text", "")}


def test_a_backend_for_every_type_comes_after_text_whatever_its_cost():
    text = Fake("text", 0, {PageType.TEXT})
    table = Fake("table", 5, {PageType.TABLE})
    cheap_generalist = Fake("anything", 1, set(PageType))  # cheaper than table, but handles every type
    registry = BackendRegistry([cheap_generalist, table, text])
    assert [b.name for b in registry.ladder(PageType.TABLE)] == ["table", "text", "anything"]
    assert [b.name for b in registry.ladder(PageType.TEXT)] == ["text", "anything"]


def test_extra_backends_join_the_ladders_by_cost():
    custom = Fake("charts", 3, {PageType.FIGURE})
    engine = build_engine(GuruConfig(backends=frozenset({"text"})), extra_backends=[custom])
    assert [b.name for b in engine.registry.ladder(PageType.FIGURE)] == ["charts", "text"]


# --- Availability --------------------------------------------------------------------


def test_registry_logs_why_a_backend_is_dropped(caplog):
    from pdf_guru.backends import unavailable

    class NeedsModels(Fake):
        def is_available(self):
            return unavailable("models not downloaded (run: download-models)")

    with caplog.at_level("INFO"):
        registry = BackendRegistry([Fake("text", 0, {PageType.TEXT}), NeedsModels("heavy", 5, {PageType.TABLE})])
    assert [b.name for b in registry.ladder(PageType.TABLE)] == ["text"]
    assert "'heavy' not used: models not downloaded (run: download-models)" in caplog.text


def test_a_crashing_availability_check_drops_only_that_backend():
    class Broken(Fake):
        def is_available(self):
            raise OSError("cannot stat models folder")

    registry = BackendRegistry([Fake("text", 0, {PageType.TEXT}), Broken("heavy", 5, {PageType.TABLE})])
    assert [b.name for b in registry.ladder(PageType.TABLE)] == ["text"]


# --- GuruConfig: choosing which backends may run ---------------------------------------


def test_text_only_is_the_plain_extractor():
    assert build_engine(GuruConfig(backends=frozenset({"text"}))).registry.in_use == ["text"]


def test_text_is_always_kept_and_unknown_names_are_ignored(caplog):
    config = GuruConfig().with_backends("table", "nonsense")
    assert config.backends == frozenset({"text", "table"})
    assert build_engine(config).registry.in_use == ["text", "table"]
    assert "nonsense" in caplog.text


def test_default_config_allows_everything_that_can_run_but_not_vision():
    in_use = build_engine().registry.in_use
    assert {"text", "table"} <= set(in_use) and "vision" not in in_use


def test_from_env_reads_pdf_guru_settings(caplog):
    config = GuruConfig.from_env({
        "PDF_GURU_BACKENDS": "text, ocr",
        "PDF_GURU_OCR_DPI": "300",
        "PDF_GURU_VISION_PAGE_LIMIT": "lots",  # not a number: logged, default kept
        "PDF_GURU_DOCLING_FORMULAS": "false",
        "PDF_GURU_DOCLING_MODELS": "/models",
    })
    assert config.backends == frozenset({"text", "ocr"})
    assert config.ocr_dpi == 300
    assert config.vision_page_limit == GuruConfig().vision_page_limit and "lots" in caplog.text
    assert config.docling_formulas is False and config.docling_models_path == "/models"


def test_from_env_with_nothing_set_is_the_default():
    assert GuruConfig.from_env({}) == GuruConfig()


def test_get_engine_is_shared_and_keeps_vision_off(monkeypatch):
    from pdf_guru import get_engine

    monkeypatch.delenv("PDF_GURU_BACKENDS", raising=False)
    get_engine.cache_clear()
    try:
        assert get_engine() is get_engine()
        names = [b.name for b in get_engine().registry.ladder(PageType.SCANNED)]
        assert "vision" not in names and names[-1] == "text"
    finally:
        get_engine.cache_clear()
