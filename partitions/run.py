"""Check or reproduce Phases 33 to 35 from the existing A19 measurement tables."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from research_tools.chapter import Chapter  # noqa: E402


def main():
    chapter = Chapter(HERE)
    args = chapter.arguments(__doc__, jobs=4, reference=True)
    chapter.prepare(args)
    if args.refit:
        extra = ["--reference"] if args.reference else []
        chapter.run("src/phase33")
        chapter.run("src/phase34", "--jobs", str(min(args.jobs, 2)))
        chapter.run("src/phase35", "--jobs", str(args.jobs), *extra)
        chapter.run("src/ceiling")
        chapter.run("src/summary35")
        chapter.run("src/figures")
        chapter.run("src/report")
    for name in ("phase33", "phase34", "ceiling", "summary35"):
        chapter.run("src/" + name, "--check")
    chapter.run("tests/check35")
    chapter.run("tests/release")
    print("Phases 33 to 35 passed all checks.", flush=True)


if __name__ == "__main__":
    main()
