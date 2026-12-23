"""Check or reproduce Phases 31 and 32 from the existing A19 measurement tables."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from research_tools.chapter import Chapter  # noqa: E402


def main():
    chapter = Chapter(HERE)
    args = chapter.arguments(__doc__, jobs=4, reference=True)
    chapter.prepare(args)
    chapter.run("tests/check_engine")
    if args.refit:
        extra = ["--reference"] if args.reference else []
        chapter.run("src/support")
        chapter.run("src/train", "--workers", str(args.jobs), *extra)
        chapter.run("src/summarize")
        chapter.run("src/phase32", "--jobs", str(args.jobs), *extra)
        chapter.run("src/figures")
        chapter.run("src/report")
    chapter.run("src/support", "--check")
    chapter.run("src/summarize", "--check")
    chapter.run("src/phase32", "--check")
    chapter.run("tests/release")
    print("Phases 31 and 32 passed all checks.", flush=True)


if __name__ == "__main__":
    main()
