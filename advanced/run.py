"""Check or regenerate the analyses from repository tables. No network needed."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from research_tools.chapter import Chapter  # noqa: E402

SCRIPTS = ("order", "transfer", "donor", "specifications", "hierarchy", "audit")


def main():
    chapter = Chapter(HERE)
    args = chapter.arguments(__doc__)
    chapter.prepare(args)
    if args.refit:
        for name in SCRIPTS + ("charts", "report"):
            chapter.run("src/" + name)
    for name in SCRIPTS:
        chapter.run("src/" + name, "--check")
    chapter.run("tests/verify")
    print("Phases 19–28 verified.")


if __name__ == "__main__":
    main()
