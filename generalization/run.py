"""Check or reproduce Phases 38 and 40 from the existing A19 measurement tables."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from research_tools.chapter import Chapter  # noqa: E402


def main():
    chapter = Chapter(HERE)
    args = chapter.arguments(__doc__, jobs=6)
    chapter.prepare(args)
    if args.refit:
        chapter.run("src/refit38", "--jobs", str(args.jobs))
        for name in [
            "bounds38",
            "summary38",
            "multiclass",
            "italy",
            "hierarchy",
            "figures",
            "report",
        ]:
            chapter.run("src/" + name)
    for name in ["multiclass", "italy", "hierarchy", "bounds38", "summary38"]:
        chapter.run("src/" + name, "--check")
    chapter.run("tests/check38")
    chapter.run("tests/release")
    print("Phases 38 and 40 passed all checks.", flush=True)


if __name__ == "__main__":
    main()
