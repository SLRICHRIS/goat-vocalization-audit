"""Check the intact release with standard-library Python before regenerating results."""

import hashlib
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def check_digests():
    manifest = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    declared = set()
    for line in manifest:
        expected, name = line.split("  ", 1)
        file = ROOT / name
        verify(file.resolve().is_relative_to(ROOT), name)
        verify(file.is_file() and file not in declared, f"Missing or repeated file {name}")
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        verify(actual == expected, f"File differs from the release: {name}")
        declared.add(file)
    files = {
        p
        for folder in ["results", "figures", "reports"]
        for p in (ROOT / folder).iterdir()
        if p.is_file() and p.suffix != ".md" and not p.name.startswith(".")
    }
    verify(files == declared and len(declared) == 79, "Manifest does not cover this release")
    return len(declared)


def check_links():
    docs = [ROOT / "README.md", ROOT / "figures/README.md", *sorted((ROOT / "docs").glob("*.md"))]
    count = 0
    for doc in docs:
        data = doc.read_text(encoding="utf-8")
        headings = re.findall(r"^#+ (.+)$", data, flags=re.MULTILINE)
        slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
        for link in re.findall(r"\]\(([^)]+)\)", data):
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            if url.path:
                target = (doc.parent / unquote(url.path)).resolve()
                verify(
                    target.is_relative_to(ROOT) and target.exists(),
                    f"Broken link in {doc.name}: {link}",
                )
            elif url.fragment:
                verify(url.fragment in slugs, f"Missing heading in {doc.name}: {link}")
            count += 1
    return count


def check_figures():
    study = ROOT / "docs/original-study.md"
    readme = study.read_text(encoding="utf-8")
    embeds = re.findall(r"!\[[^\]]+\]\((\.\./figures/[^)]+\.png)\)", readme)
    figures = sorted((ROOT / "figures").glob("*.png"))
    verify(
        len(embeds) == len(figures) == 11
        and {(study.parent / x).resolve() for x in embeds} == set(figures),
        "Figure coverage",
    )
    for index, png in enumerate(figures, 1):
        pdf = png.with_suffix(".pdf")
        verify(png.name.startswith(f"{index:02d}_"), png.name)
        verify(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), png.name)
        verify(pdf.read_bytes().startswith(b"%PDF-"), pdf.name)
        verify(
            f"](../{pdf.relative_to(ROOT).as_posix()})" in readme, f"Missing PDF link: {pdf.name}"
        )


if __name__ == "__main__":
    n = check_digests()
    links = check_links()
    check_figures()
    print(f"Verified {n} file checksums, {links} local links and all 11 PNG/PDF figure pairs.")
