"""Audit Italian VOCAPRA WAVs without extracting or redistributing recordings.

Run OPENBLAS_NUM_THREADS=1 python analysis/italy_integrity.py path/to/goat_bleatings.zip

Three different checks are kept separate.
1. SHA-256 for archived files, decoded PCM and PCM trimmed of edge zeros.
2. Exact shared excerpts. Use 281-sample windows centered at local maxima
   of absolute PCM within +/-140 samples, with nonzero center. A shared
   fingerprint proposes a lag, never a verdict. Count only pairs with a
   sample-verified contiguous identical nonconstant run >= 250 ms. Verify
   that every 4000-sample window in this archive contains a whole anchor.
   Any identical excerpt that long must therefore share such a fingerprint.
   Gain changes or edits can still prevent exact matches.
3. Full-waveform near copies. Center and L2-normalize separately, then take
   maximum absolute correlation over all lags with full-recording energies.
   This is invariant to gain, polarity and position, but not time warping,
   filtering or nonlinear edits. Flag >= .95, review .90 to < .95.
   Instead of computing >8 million full correlations, screen by a spectral
   bound. Zero-pad to N >= 2 * longest length, so all linear lags appear in
   a circular correlation. By the triangle inequality and Cauchy-Schwarz
   within each frequency block, for unit-norm clips x,y and any shift t,
       |<x,shift(y,t)>| <= sum_b ||FFT(x)_b|| * ||FFT(y)_b||
   with a unitary FFT. Weight interior positive bins by sqrt(2) for real
   waveforms. A small numerical margin is used before verifying candidates
   at the original sample rate. Audio with an identical excerpt can have a
   low full-recording score. Audit both checks independently.

Filename groups remove only the final .s<number>.wav from each basename.
These labels are proxies, not known farm, session, source, or animal IDs.
Thresholds are diagnostic choices, not tests of statistical significance.
"""

import argparse
import csv
import io
import json
import re
import wave
from collections import Counter, defaultdict
from hashlib import blake2b, sha256
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import fft, ndimage, signal

FS = 16000
MIN_RUN = FS // 4
RADIUS = 140
REVIEW, FLAG = 0.90, 0.95
OUT = Path("results")


def read_waves(path):
    rows, audio = [], []
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            p = Path(name)
            if not name.lower().endswith(".wav") or "__MACOSX" in name or p.name.startswith("._"):
                continue
            prefix, num = re.fullmatch(r"(.+)\.s(\d+)\.wav", p.name).groups()
            raw = z.read(name)
            with wave.open(io.BytesIO(raw)) as f:
                assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, FS)
                pcm = f.readframes(f.getnframes())
            x = np.frombuffer(pcm, dtype="<i2")
            nz = np.flatnonzero(x)
            assert len(nz) and np.ptp(x.astype(np.int32)) > 0
            trimmed = x[nz[0] : nz[-1] + 1].tobytes()
            rows.append(
                dict(
                    file=name,
                    split=p.parts[-3],
                    context=p.parts[-2],
                    stem=prefix,
                    suffix=int(num),
                    length=len(x),
                    file_sha=sha256(raw).digest(),
                    pcm_sha=sha256(pcm).digest(),
                    trimmed_sha=sha256(trimmed).digest(),
                )
            )
            audio.append(x)
    assert len(rows) == 4147 and set(r["split"] for r in rows) == {"training", "testing"}
    return rows, audio


def digest_groups(rows, key):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row[key]].append(i)
    pairs = {p for g in groups.values() if len(g) > 1 for p in combinations(g, 2)}
    return len(groups), pairs


def find_excerpts(waves):
    table = defaultdict(list)
    offsets = set()
    max_gap = 0
    for i, x in enumerate(waves):
        y = np.abs(x.astype(np.int32))
        m = ndimage.maximum_filter1d(y, 2 * RADIUS + 1)
        peaks = np.flatnonzero((y == m) & (y > 0))
        centers = peaks[(peaks >= RADIUS) & (peaks < len(y) - RADIUS)]
        # A 4000-sample window has 4000-2*RADIUS eligible centers. Check
        # the largest gap, including both ends, against this threshold.
        gap = int(np.diff(np.r_[RADIUS - 1, centers, len(y) - RADIUS]).max())
        assert gap <= MIN_RUN - 2 * RADIUS
        max_gap = max(max_gap, gap)
        for q in centers:
            k = int(q)
            h = blake2b(x[k - RADIUS : k + RADIUS + 1], digest_size=16).digest()
            for j, t in table[h]:
                if j != i:
                    offsets.add((j, i, t - k))
            table[h].append((i, k))
    hits = {}
    for a, b, lag in sorted(offsets):
        s, t = max(0, lag), max(0, -lag)
        n = min(len(waves[a]) - s, len(waves[b]) - t)
        if n < MIN_RUN:
            continue
        equal = waves[a][s : s + n] == waves[b][t : t + n]
        edges = np.flatnonzero(np.diff(np.r_[False, equal, False]))
        starts, ends = edges[::2], edges[1::2]
        if not len(starts):
            continue
        idx = np.argmax(ends - starts)
        n_eq = int(ends[idx] - starts[idx])
        if n_eq < MIN_RUN or n_eq <= hits.get((a, b), (0,))[0]:
            continue
        sa, sb = int(s + starts[idx]), int(t + starts[idx])
        v = waves[a][sa : sa + n_eq]
        if v.max() == v.min():
            continue
        assert np.array_equal(v, waves[b][sb : sb + n_eq])
        hits[a, b] = (n_eq, sa, sb)
    return hits, max_gap


def unit(x):
    x = x.astype(np.float64)
    x -= x.mean()
    return x / np.sqrt(np.sum(x * x))


def spectral_bound(waves):
    nfft = max(90000, 2 * max(map(len, waves)))
    bins = 40
    blocks = []
    for w in waves:
        z = fft.rfft(unit(w), n=nfft, norm="ortho", workers=1)
        sq = z.real**2 + z.imag**2
        sq[1:-1] *= 2
        vec = np.sqrt(np.add.reduceat(sq, np.arange(0, len(sq), bins)))
        blocks.append(vec)
    mat = np.stack(blocks)
    assert np.allclose((mat * mat).sum(axis=1), 1)
    candidates = set()
    for lo in range(0, len(waves), 96):
        hi = min(len(waves), lo + 96)
        bound = mat[lo:hi] @ mat[:hi].T
        i, j = np.where(bound >= REVIEW - 1e-9)
        candidates.update((int(b), int(a + lo)) for a, b in zip(i, j) if b < a + lo)
    return candidates


def align(a, b):
    x, y = unit(a), unit(b)
    c = signal.correlate(x, y, mode="full", method="fft")
    k = int(abs(c).argmax())
    lag = k - len(y) + 1
    s, t = max(0, lag), max(0, -lag)
    n = min(len(x) - s, len(y) - t)
    direct = np.sum(x[s : s + n] * y[t : t + n])
    assert abs(direct - c[k]) < 1e-9
    return float(abs(direct)), lag


def stem_summary(rows):
    ids = defaultdict(list)
    for i, r in enumerate(rows):
        ids[r["stem"]].append(i)
    all_groups = []
    for st, idx in sorted(ids.items()):
        counts = Counter(rows[i]["split"] for i in idx)
        ctxs = sorted(set(rows[i]["context"] for i in idx))
        all_groups.append(
            dict(
                stem=st,
                context=" | ".join(ctxs),
                n_contexts=len(ctxs),
                training=counts["training"],
                testing=counts["testing"],
                shared=int(len(counts) > 1),
                total=len(idx),
            )
        )
    return all_groups


def pair_summary(rows, pairs):
    pairs = set(pairs)
    diff = [(i, j) for i, j in pairs if rows[i]["split"] != rows[j]["split"]]
    return dict(
        pairs=len(pairs),
        train_pairs=sum(rows[i]["split"] == rows[j]["split"] == "training" for i, j in pairs),
        test_pairs=sum(rows[i]["split"] == rows[j]["split"] == "testing" for i, j in pairs),
        cross_split_pairs=len(diff),
        affected_test_files=len({i for p in diff for i in p if rows[i]["split"] == "testing"}),
        cross_context_pairs=sum(rows[i]["context"] != rows[j]["context"] for i, j in pairs),
        different_stem_pairs=sum(rows[i]["stem"] != rows[j]["stem"] for i, j in pairs),
    )


def save_csv(base, records):
    with (OUT / ("IT_integrity_" + base + ".csv")).open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)


def main(path):
    OUT.mkdir(exist_ok=True)
    rows, waves = read_waves(path)
    groups = stem_summary(rows)
    save_csv("stems", groups)
    info = dict(
        n=len(rows),
        n_pairs=len(rows) * (len(rows) - 1) // 2,
        n_samples_distribution=dict(sorted(Counter(map(len, waves)).items())),
        primary_min_equal_seconds=MIN_RUN / FS,
        whole_review_threshold=REVIEW,
        whole_high_threshold=FLAG,
    )
    by_hash = {}
    for k in ("file_sha", "pcm_sha", "trimmed_sha"):
        nd, pairs = digest_groups(rows, k)
        by_hash[k] = pairs
        info[k] = dict(n_distinct=nd, **pair_summary(rows, pairs))
    exact = by_hash["file_sha"]
    print("Exact:", info["file_sha"], flush=True)
    excerpts, max_gap = find_excerpts(waves)
    info["anchor_gap_samples_max"] = max_gap
    info["anchor_gap_samples_limit"] = MIN_RUN - 2 * RADIUS
    info["exact_excerpt_including_whole"] = pair_summary(rows, excerpts)
    info["exact_excerpt_excluding_whole"] = pair_summary(rows, set(excerpts) - exact)
    print(
        "Repeated excerpts, including identical files:",
        info["exact_excerpt_including_whole"],
        flush=True,
    )
    candidates = spectral_bound(waves)
    info["spectral_candidates"] = len(candidates)
    print("Spectral bound candidates:", len(candidates), flush=True)
    near = {}
    for a, b in sorted(candidates | set(excerpts) | exact):
        score, lag = align(waves[a], waves[b])
        if score >= REVIEW or (a, b) in excerpts or (a, b) in exact:
            near[a, b] = (score, lag)
    assert exact <= set(excerpts) <= set(near)
    flagged = {p for p, (s, lag) in near.items() if s >= FLAG}
    review = {p for p, (s, lag) in near.items() if REVIEW <= s < FLAG}
    info["whole_high_including_exact"] = pair_summary(rows, flagged)
    info["whole_high_excluding_exact"] = pair_summary(rows, flagged - exact)
    info["whole_review_only"] = pair_summary(rows, review)
    info["all_matches"] = pair_summary(rows, near)
    info["all_matches_note"] = (
        "Union of exact PCM excerpts of >=250 ms and whole-signal "
        "|correlation| >=0.90. Overlap is an audio property, not proof of a duplicate event."
    )
    print("All exact-shared segments and whole-waveform flags:", info["all_matches"], flush=True)
    records = []
    for (a, b), (score, lag) in sorted(near.items()):
        n, sa, sb = excerpts.get((a, b), (0, "", ""))
        run = waves[a][sa : sa + n] if n else None
        records.append(
            dict(
                file_a=rows[a]["file"],
                file_b=rows[b]["file"],
                cross_split=int(rows[a]["split"] != rows[b]["split"]),
                same_stem=int(rows[a]["stem"] == rows[b]["stem"]),
                same_context=int(rows[a]["context"] == rows[b]["context"]),
                exact_wav=int((a, b) in exact),
                identical_run_samples=n,
                identical_run_s=n / FS,
                run_start_a=sa,
                run_start_b=sb,
                run_unique_pcm=int(len(np.unique(run))) if n else None,
                run_nonzero_fraction=float(np.count_nonzero(run) / n) if n else None,
                abs_whole_corr=score,
                lag_samples=lag,
                whole_flag="high" if score >= FLAG else "review" if score >= REVIEW else "below",
            )
        )
    save_csv("pairs", records)
    info["min_distinct_values_in_run"] = min(
        r["run_unique_pcm"] for r in records if r["identical_run_samples"]
    )
    info["min_nonzero_fraction_in_run"] = min(
        r["run_nonzero_fraction"] for r in records if r["identical_run_samples"]
    )
    labels = sorted(set(r["context"] for r in rows))
    by_context = []
    for label in ["All"] + labels:
        ctx = [g for g in groups if label == "All" or g["context"] == label]
        ids = {i for i, r in enumerate(rows) if label == "All" or r["context"] == label}

        def affected(pairs):
            return len(
                {
                    i
                    for a, b in pairs
                    if rows[a]["split"] != rows[b]["split"]
                    for i in (a, b)
                    if i in ids and rows[i]["split"] == "testing"
                }
            )

        by_context.append(
            dict(
                context=label,
                clips=len(ids),
                training=sum(g["training"] for g in ctx),
                testing=sum(g["testing"] for g in ctx),
                stems=len(ctx),
                shared_stems=sum(g["shared"] for g in ctx),
                test_files_with_training_stem=sum(g["testing"] for g in ctx if g["shared"]),
                test_files_with_exact_train_copy=affected(exact),
                test_files_with_train_excerpt_incl_exact=affected(excerpts),
                test_files_with_train_excerpt_500ms=affected(
                    p for p, (n, *_) in excerpts.items() if n >= FS // 2
                ),
                test_files_with_train_excerpt_1s=affected(
                    p for p, (n, *_) in excerpts.items() if n >= FS
                ),
                test_files_with_any_train_match=affected(near),
            )
        )
    save_csv("contexts", by_context)
    info["stems_note"] = (
        "Only terminal .s<number>.wav removed. Stems are not verified source, animal, farm or session IDs."
    )
    info["stems_crossing_contexts"] = sum(g["n_contexts"] > 1 for g in groups)
    info["by_context"] = by_context
    (OUT / "IT_integrity.json").write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
    print(by_context[0], by_context[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)
