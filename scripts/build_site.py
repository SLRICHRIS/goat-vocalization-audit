"""Generate the public research site from archived observations and reports, offline."""

import argparse
import csv
import gzip
import re
import shutil
from collections import Counter
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from statistics import median
from string import Template
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/SLRICHRIS/goat-vocalization-audit"
REPORTS = (
    ("1–5", "Original recording audit", "reports"),
    ("6–13", "Overlap, callers and transfer", "extension"),
    ("14–18", "Recording order and individual influence", "followup"),
    ("19–28", "Training composition and sensitivity", "advanced"),
    ("A19–A30", "Model selection on unfamiliar animals", "audit"),
    ("31–32", "Full retraining", "refits"),
    ("33–35", "Grouped validation", "partitions"),
    ("38 & 40", "Refits, multiple classes and species", "generalization"),
)


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def rows(name):
    path = ROOT / name
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def controls(legend, name, tabs):
    """Native radios keep context changes keyboard accessible without JavaScript."""
    buttons, panels = [], []
    for index, (title, content) in enumerate(tabs):
        key = f"{name}-{index}"
        checked = " checked" if not index else ""
        buttons.append(
            f'<input id="{key}" type="radio" name="{name}" aria-controls="panel-{key}"{checked}>'
            f'<label for="{key}">{title}</label>'
        )
        panels.append(f'<section id="panel-{key}" aria-label="{title}">{content}</section>')
    return (
        f'<fieldset class="choices {name}"><legend class="vh">{legend}</legend>'
        + "\n".join(buttons + panels)
        + "</fieldset>"
    )


def spectrum():
    """Mirrored counts of equally wide bins, with the same scales across both views."""
    estimates = {
        r["window"]: r
        for r in rows("results/isolation_between_studies.csv")
        if r["unit"] == "all_files" and r["feature"] == "centroid_hz"
    }
    tabs = []
    for window, title in [("peak350", "350 ms"), ("calls", "Full clips")]:
        points = []
        summary = []
        accessibility = []
        for code, name, context, key in [
            ("IT", "Italy", "Social isolation", "a"),
            ("UK", "UK", "ShortIsolation", "b"),
        ]:
            values = [
                float(r["centroid_hz"])
                for r in rows(f"results/{code}_{window}.csv")
                if r["context"] == context
            ]
            center = median(values)
            recorded = estimates[window]
            require(len(values) == int(recorded["n_" + key]), "Unexpected isolation cohort")
            require(abs(center - float(recorded["median_" + key])) < 1e-8, "Median differs")
            summary.append(
                f"<div><b>{name} · {len(values)} files</b>"
                f"<strong>{center:,.1f} <span>Hz median</span></strong></div>"
            )
            counts = Counter(int(value // 50) for value in values)
            require(
                min(values) >= 0 and max(values) < 2500 and max(counts.values()) <= 25,
                "Review the fixed histogram axes",
            )
            above = code == "IT"
            points.append(f'<g class="{code.lower()}">')
            for index, count in sorted(counts.items()):
                height = count * 5
                y = 141 - height if above else 141
                label = f"{name}, {index * 50} to under {(index + 1) * 50} Hz, {count} files"
                points.append(
                    f'<rect x="{43 + index * 10}" y="{y}" width="8" height="{height}" rx="1">'
                    f"<title>{label}</title></rect>"
                )
            pos = 42 + center / 5
            points.append(
                f'<line class="med" x1="{pos:.2f}" x2="{pos:.2f}" y1="141" '
                f'y2="{15 if above else 267}"/></g>'
            )
            accessibility.append(f"{name} {'above' if above else 'below'} zero")
        ticks = "".join(
            f'<text text-anchor="middle" class="ticks" x="{42 + n * 100}" y="291">{n * 500:,}</text>'
            for n in range(6)
        )
        grid = "".join(
            f'<line class="grid" x1="42" x2="542" y1="{y}" y2="{y}"/>'
            f'<text class="count" text-anchor="end" x="31" y="{y + 5}">{abs(n)}</text>'
            for n in (-20, -10, 0, 10, 20)
            for y in (141 - n * 5,)
        )
        chart = (
            f'<div class="metrics">{"".join(summary)}</div>'
            f'<svg class="chart" viewBox="0 0 570 307" role="img" '
            f'aria-label="Spectral centroid in Hz. {", ".join(accessibility)}. '
            'UK files are concentrated at lower frequencies.">'
            f"{grid}{ticks}{''.join(points)}"
            '<line class="base" x1="42" x2="542" y1="141" y2="141"/></svg>'
        )
        tabs.append((title, chart))
    return controls("Analysis window", "spectrum-view", tabs)


def overlap():
    total, *contexts = rows("results/IT_integrity_contexts.csv")
    require(total["context"] == "All" and len(contexts) == 8, "Italian context totals")
    tabs = []
    for suffix, title in [("incl_exact", "250 ms"), ("500ms", "500 ms"), ("1s", "1 second")]:
        key = "test_files_with_train_excerpt_" + suffix
        for column in ("testing", key):
            require(sum(int(r[column]) for r in contexts) == int(total[column]), column)
        count, n = int(total[key]), int(total["testing"])
        content = [f'<p class="sum">{count} / {n} files &nbsp; · &nbsp; {count / n:.1%}</p>']
        for r in contexts:
            a, b = int(r[key]), int(r["testing"])
            content.append(
                f'<div class="row"><span>{escape(r["context"])}</span>'
                f'<span class="track" aria-hidden="true"><i style="width:{a / b:.4%}"></i></span>'
                f"<b>{a}/{b}</b></div>"
            )
        tabs.append((title, "".join(content)))
    return controls("Minimum shared duration", "threshold", tabs)


def losses():
    data = {mode: {} for mode in ["frozen", "rebuild", "preserve"]}
    for r in rows("validation/tables/39b_estimates.csv.gz"):
        if (r["task"], r["rule"], r["metric"], r["deleted"]) != (
            "UK paired",
            "Optimized minus GroupKFold",
            "brier",
            "1",
        ):
            continue
        goat, mode = r["omitted_ids"], r["mode"]
        require(r["ok"] == "1" and goat not in data[mode], "Missing or duplicate refit")
        data[mode][goat] = float(r["refit"])
        if mode == "rebuild":
            data["frozen"][goat] = float(r["frozen"])
    tabs = []
    for mode, title in [
        ("rebuild", "Rebuild folds"),
        ("preserve", "Keep folds"),
        ("frozen", "Fixed predictions"),
    ]:
        values = data[mode]
        require(len(values) == 10 and values.keys() == data["frozen"].keys(), "Omission panel")
        w, t = (
            sum(x < -1e-12 for x in values.values()),
            sum(abs(x) <= 1e-12 for x in values.values()),
        )
        score = " · ".join(
            f"{n} {s}" + ("" if n == 1 else suffix)
            for n, s, suffix in [(w, "win", "s"), (t, "tie", "s"), (10 - w - t, "loss", "es")]
        )
        content = [f'<p class="sum">{score}</p>']
        for goat, x in sorted(values.items()):
            require(-0.12 <= x <= 0.05 and goat.isdigit(), "Invalid omission record")
            x = 0 if abs(x) <= 1e-12 else x
            color = "higher" if x > 0 else "lower" if x < 0 else "zero"
            left = (0.12 + min(x, 0)) / 0.17
            width = "" if not x else f"width:{abs(x) / 0.17:.5%}"
            value = f"{x:+.4f}".replace("-", "−") if x else "0.0000"
            content.append(
                f'<div class="row"><span><span class="vh">Omitted goat </span>{goat}</span>'
                f'<span class="track" aria-hidden="true"><i class="{color}" '
                f'style="left:{left:.5%};{width}"></i></span><b>{value}</b></div>'
            )
        tabs.append((title, "".join(content)))
    return controls("Validation procedure", "loss", tabs)


class LinkCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if key := attrs.get("id"):
            require(key not in self.ids, "Repeated ID " + key)
            self.ids.add(key)
        for name in ("for", "aria-controls"):
            if name in attrs:
                self.targets.add(attrs[name])
        for name in ("href", "src"):
            if name in attrs:
                self.links.append((tag, attrs[name]))

    def validate(self, directory, blob):
        require(self.targets <= self.ids, "Label or control lacks its target")
        for tag, link in self.links:
            if link.startswith("#"):
                require(link[1:] in self.ids, link)
            elif link.startswith(blob + "/"):
                require(tag == "a" and (ROOT / link[len(blob) + 1 :]).is_file(), link)
            elif link == REPO:
                require(tag == "a", link)
            else:
                url = urlsplit(link)
                path = (directory / url.path).resolve()
                require(
                    not (url.scheme or url.netloc)
                    and path.is_relative_to(directory)
                    and path.is_file(),
                    link,
                )


def build(destination, revision="main"):
    require(re.fullmatch(r"main|[a-f0-9]{40}", revision), "Use main or a full commit SHA")
    blob = REPO + "/blob/" + revision
    destination = destination.resolve()
    with TemporaryDirectory() as tmp:
        stage = Path(tmp).resolve()
        (stage / "reports").mkdir()
        report_links = []
        for label, title, folder in REPORTS:
            (report,) = list((ROOT / folder).glob("*.pdf"))
            require(report.read_bytes().startswith(b"%PDF-"), str(report))
            shutil.copyfile(report, stage / "reports" / report.name)
            report_links.append(
                f'<a href="reports/{report.name}"><small>{escape(label)}</small>'
                f"<span>{escape(title)}</span><small>PDF ↗</small></a>"
            )
        for asset in ("style.css", "mark.svg"):
            shutil.copyfile(ROOT / "site" / asset, stage / asset)
        shutil.copyfile(ROOT / "figures/02_exact_overlap.png", stage / "overlap.png")
        source = Template((ROOT / "site/index.html").read_text(encoding="utf-8"))
        html = source.substitute(
            repo=REPO,
            blob=blob,
            spectrum=spectrum(),
            overlap=overlap(),
            losses=losses(),
            reports="\n".join(report_links),
        )
        checker = LinkCheck()
        checker.feed(html)
        checker.close()
        checker.validate(stage, blob)
        (stage / "index.html").write_text(html, encoding="utf-8", newline="\n")
        (stage / ".nojekyll").touch()
        # Only publish the allow-listed assets. Never include local files in a reused target.
        if destination.exists():
            for path in destination.rglob("*"):
                require(
                    not path.is_symlink() and (stage / path.relative_to(destination)).exists(),
                    f"Use a clean output directory, unexpected entry {path}",
                )
        shutil.copytree(stage, destination, dirs_exist_ok=True)
    print(
        f"Built {destination} with {len(REPORTS)} reports and {len(checker.links)} checked links."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/site")
    parser.add_argument("--revision", default="main", help="Commit for immutable links")
    options = parser.parse_args()
    build(options.output, options.revision)
