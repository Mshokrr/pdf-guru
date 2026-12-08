"""Example: parse one PDF with several sets of backends, and compare.

Set DOCUMENT_PATH and BACKEND_SETS below (or pass a path as the first argument), then
run from the repo root:

    uv run python examples/load_document.py
    uv run python examples/load_document.py ~/Downloads/report.pdf

Each set in BACKEND_SETS gets its own engine, built with build_engine(GuruConfig(...)).
["text"] is plain text extraction, with no routing; add backends to see what each one
changes. A backend that cannot run here (extra not installed, models not downloaded,
no vision model) is dropped, and the run says so.

For each run it prints the backends in use, every page's backend and size with a
preview, and the timings; at the end, one line per run to compare them. With
SAVE_OUTPUT, the Markdown of each run is written to examples/output/ (gitignored).
"""

import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# ---- set me -------------------------------------------------------------------
DOCUMENT_PATH = "tests/fixtures/two-column-paper.pdf"  # absolute, or relative to the repo root
BACKEND_SETS = [
    ["text"],                                         # plain text extraction
    ["text", "table"],                                # + tables as Markdown
    ["text", "table", "ocr", "docling", "vision"],    # everything that can run here
]
WARM_RUNS = 2        # extra runs after the first, to time without model loading; 0 to skip
PREVIEW_CHARS = 160  # characters of each page to print; 0 for none
SAVE_OUTPUT = True
# --------------------------------------------------------------------------------

from pdf_guru import GuruConfig, build_engine  # noqa: E402


def run(path: Path, backends: list[str]) -> dict:
    start = time.perf_counter()
    engine = build_engine(GuruConfig().with_backends(*backends))
    build_ms = (time.perf_counter() - start) * 1000
    in_use = engine.registry.in_use
    pdf = path.read_bytes()

    start = time.perf_counter()
    parsed = engine.parse(pdf, source=str(path))
    first_ms = (time.perf_counter() - start) * 1000
    warm = []
    for _ in range(WARM_RUNS):
        start = time.perf_counter()
        engine.parse(pdf, source=str(path))
        warm.append((time.perf_counter() - start) * 1000)

    label = "+".join(backends)
    print(f"\n=== {label}")
    dropped = [b for b in backends if b not in in_use]
    print(f"in use: {', '.join(in_use)}" + (f"   (not available here: {', '.join(dropped)})" if dropped else ""))
    for page in parsed.pages:
        text = page.content.strip()
        line = f"  page {page.index + 1:>3}  {page.backend:<8} {len(text):>6} chars"
        if PREVIEW_CHARS and text:
            line += "   " + text[:PREVIEW_CHARS].replace("\n", " ⏎ ")
        print(line)
    timing = f"engine built in {build_ms:.0f} ms; parse {first_ms:.0f} ms first run"
    if warm:
        timing += f", {min(warm):.0f} ms warm (best of {len(warm)})"
    print(timing)

    if SAVE_OUTPUT:
        out = Path(__file__).parent / "output" / f"{path.stem}.{label}.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(parsed.markdown)
        print(f"output: {out.relative_to(REPO)}")

    return {
        "label": label,
        "pages_with_text": sum(1 for p in parsed.pages if p.content.strip()),
        "pages": len(parsed.pages),
        "chars": sum(len(p.content) for p in parsed.pages),
        "tables": sum(p.content.count("\n| --- ") + p.content.startswith("| --- ") for p in parsed.pages),
        "parsers": Counter(p.backend for p in parsed.pages),
        "ms": min(warm) if warm else first_ms,
    }


def main(path: Path) -> None:
    print(f"{path.name}")
    results = [run(path, backends) for backends in BACKEND_SETS]
    print(f"\n{'run':<40} {'pages with text':>15} {'chars':>8} {'tables':>6} {'ms':>8}  parsers")
    for r in results:
        parsers = ", ".join(f"{n} {p}" for p, n in r["parsers"].most_common())
        print(f"{r['label']:<40} {r['pages_with_text']:>8} of {r['pages']:<4} {r['chars']:>8} {r['tables']:>6} {r['ms']:>8.0f}  {parsers}")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else DOCUMENT_PATH).expanduser()
    main(target if target.is_absolute() else REPO / target)
