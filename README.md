# pdf-guru

Page-by-page PDF parsing. Each page is classified first, cheaply, then read by the cheapest backend that can handle it. Pages run in parallel and come back as one ordered Markdown document. A page whose backend fails or returns nothing moves to the next backend on its own fallback ladder, so no page ends up worse off than with plain text extraction.

```python
import pdf_guru

parsed = pdf_guru.parse("paper.pdf")   # a path or raw bytes
print(parsed.markdown)                  # every page, in order
for page in parsed.pages:
    print(page.index, page.backend, len(page.content))
```

Most PDF tools apply one method to the whole file: either cheap text extraction, which mangles tables and returns nothing for scans, or a heavy ML pipeline, which costs seconds on every page, including the easy ones. pdf-guru decides page by page instead. On a 16-page paper, 11 pages of prose are read in milliseconds and only the 5 table pages get table reconstruction. On a mixed document, the scanned page goes to OCR and the rest never touch a model.

## Install

```bash
pip install pdf-guru                    # text + table backends: small, no models
pip install "pdf-guru[ocr]"             # + OCR for scanned pages (RapidOCR, offline, ~100 MB)
pip install "pdf-guru[docling]"         # + Docling: formulas, code, forms, slides (pulls in PyTorch)
pip install "pdf-guru[langchain]"       # + a LangChain document loader and vision adapter
pip install "pdf-guru[all]"
```

Docling also needs its models downloaded once, ahead of time: `docling-tools models download`. Until they are on disk, the Docling backend reports itself unavailable, so pdf-guru never starts a model download in the middle of a run.

## How a PDF is parsed

```mermaid
flowchart TD
    A["parse(bytes, source)"] --> B["read_document_info<br/>page count, title, author"]
    B --> C["PageClassifier<br/>one PDFium pass, ~4 ms a page"]
    C --> D["plan: each page → first backend on its ladder"]
    D --> E["group consecutive pages per backend<br/>split into chunks (max_workers)"]
    E --> F["backends run in parallel<br/>each on its own thread pool"]
    F --> G{"page failed?<br/>raised, empty, or timed out"}
    G -- "yes: next backend on its ladder" --> E
    G -- "no, or ladder ended" --> H["ParsedPDF, pages in order"]
```

**Page types** (first matching rule wins): `blank`, `scanned`, `form`, `slide`, `figure`, `table`, `math`, `code`, `text`. Each type comes from cheap measurements PDFium already has: character counts, image and drawing coverage, rows of numbers, math and monospaced font shares, font size, orientation, form fields.

**Backends, by cost:**

| Backend | Reads | Cost | Available when |
|---|---|---|---|
| `text` | text pages; every page's fallback (pypdfium2, pypdf if that fails) | ms a page | always |
| `table` | borderless tables of numbers, rebuilt as Markdown from character positions | ms a page | always |
| `ocr` | scanned pages (RapidOCR) | ~1.5 s a page | `[ocr]` installed |
| `docling` | formulas as LaTeX, code blocks, form fields, slides | seconds a page | `[docling]` installed and models downloaded |
| `vision` | anything every other backend failed on, including charts | money a page | you pass a vision model |

**The ladder for a page:** first the backends made for its type (cheapest first), then `text`, then backends that handle every type (`vision`). Only pages that fail climb, so pages that read well never pay for a costlier backend.

Run `pdf-guru backends` to see which ones can run on your machine, and why not.

## Configuration

Everything goes into one object, `GuruConfig`. Pass it in from code, or read it from the environment:

```python
from pdf_guru import GuruConfig, build_engine

engine = build_engine(GuruConfig(
    backends=frozenset({"text", "table", "ocr"}),   # None (default): everything that can run
    ocr_dpi=300,
))
parsed = engine.parse(pdf_bytes, source="https://example.com/paper.pdf")

engine = build_engine(GuruConfig.from_env())        # PDF_GURU_* variables, see below
```

Build one engine per application and reuse it. It owns the worker pools, and it checks each backend's availability once, when it is built. `pdf_guru.parse()` and the LangChain loader share a default engine built from the environment.

| Variable | Default | |
|---|---|---|
| `PDF_GURU_BACKENDS` | all | comma-separated; `text` is always kept |
| `PDF_GURU_OCR_DPI`, `PDF_GURU_OCR_MIN_SCORE` | 200, 0.5 | |
| `PDF_GURU_DOCLING_MODELS` | `~/.cache/docling/models` | folder of downloaded models |
| `PDF_GURU_DOCLING_FORMULAS` | true | equations to LaTeX (an extra model) |
| `PDF_GURU_VISION_PAGE_LIMIT`, `_TIMEOUT`, `_DPI` | 20, 60, 150 | |

### Vision: bring your own model

pdf-guru holds no provider, model name or API key. The vision backend is off until you inject a model, which can be any callable `(png_bytes, prompt) -> markdown`:

```python
def my_model(png: bytes, prompt: str) -> str:
    ...  # call your provider; set its timeout here

engine = build_engine(GuruConfig(vision_model=my_model, vision_page_limit=10))
```

With LangChain, any chat model that accepts images works, Azure OpenAI included:

```python
from langchain_openai import AzureChatOpenAI
from pdf_guru.integrations.langchain import LangChainVisionModel

chat = AzureChatOpenAI(azure_deployment="gpt-4o", api_version="...", timeout=60, max_retries=1)
engine = build_engine(GuruConfig(vision_model=LangChainVisionModel(chat)))
```

`vision_page_limit` caps how many pages of one document go to the model, which bounds the cost of a single bad PDF.

## LangChain loader

```python
from pdf_guru.integrations.langchain import PDFGuruLoader

docs = PDFGuruLoader("paper.pdf", metadata={"link": "https://..."}).load()
# one Document per page; metadata: source, file_path, page, total_pages, title, author, parser
```

## Command line

```bash
pdf-guru parse paper.pdf                       # Markdown to stdout, a summary to stderr
pdf-guru parse paper.pdf -o paper.md --backends text,table
pdf-guru parse paper.pdf --page-markers        # <!-- page N: backend --> before each page
pdf-guru parse paper.pdf --json                # one JSON object per page
pdf-guru classify paper.pdf                    # each page's type, backend and reason; no parsing
pdf-guru backends                              # what can run here
pdf-guru -v parse paper.pdf                    # log every routing decision and fallback
```

## Adding a backend

A backend is any object with these attributes and two methods (`pdf_guru.PageBackend`):

```python
from pdf_guru import AVAILABLE, PageResult, PageType, build_engine

class ChartBackend:
    name = "charts"
    cost = 3                                   # where it sits on the ladder
    handles = frozenset({PageType.FIGURE})     # page types it is made for
    max_workers = 2                            # chunks it can work on at once (process-wide)
    page_limit = None                          # most pages of one document it may read
    timeout = 20.0                             # seconds a page before the engine moves on

    def is_available(self):
        return AVAILABLE                       # or unavailable("why, and how to fix it")

    def parse(self, pdf: bytes, pages):
        return [PageResult(index=i, content=..., backend=self.name) for i in pages]

engine = build_engine(extra_backends=[ChartBackend()])
```

Nothing else changes. The registry places the new backend on the ladders by its `cost` and `handles`.

## Failure handling

- **A backend raises or returns nothing:** that batch's pages move to the next backend on their ladder (logged). Blank pages are allowed to be empty.
- **A backend is too slow:** each chunk gets `timeout × pages`. The backend checks the deadline between pages, and the engine stops waiting at it, so a document always finishes. Python cannot stop a thread, so a stuck call keeps its worker until it returns. While every worker of a backend is held this way, that backend gets no new work.
- **A backend can't run here:** it is dropped when the engine is built, with the reason and the fix in the log.
- **Thread safety:** PDFium is not thread-safe, so every PDFium call in the process shares one lock. That is why the PDFium-bound backends (`text`, `table`) run on one worker each.

## Known limits

- One PDFium call that never returns still holds the shared lock. Recovering from that needs a killable worker process, which isn't built yet.
- "Failed" means raised or empty: wrong but non-empty output is accepted. The table backend never reports failure, so Docling never gets a second try at a table.
- The table backend handles tables of numbers only. Headers spanning two columns are split, and tables across pages are not joined.
- Docling has only been verified on a few pages, and vision only against fake models.
- The `math`, `code`, `form`, `slide` and `blank` types are tested on generated pages only.

## Development

```bash
uv sync                                  # dev tools + langchain-core
uv sync --extra ocr                      # to run the OCR tests too
uv run python tests/fetch_fixtures.py    # optional: the BERT and RoBERTa papers from arXiv
uv run pytest
```

The tests are offline. A PDF generated in code, with one page of every type, means a fresh clone tests everything with no downloads. Tests that need the downloaded papers skip themselves until those are present.

## Origin

pdf-guru started as the PDF page router inside [GPT Researcher](https://github.com/assafelovic/gpt-researcher)'s `PDFLoader` and was extracted into a standalone SDK. It owns its dependencies, and any LLM access is injected, not looked up. All dependencies are permissively licensed (Apache-2.0, MIT, BSD; Docling's models are CDLA-Permissive-2.0).

## License

Apache-2.0
