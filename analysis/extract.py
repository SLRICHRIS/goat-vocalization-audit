"""Reproducible audio audit. Run from project root, see README."""

import argparse
import hashlib
import io
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth as pm
import pyarrow.parquet as pq
from acoustics import analyze
from scipy.io import wavfile

out = Path("results")
out.mkdir(exist_ok=True)
data = Path("data")
data.mkdir(exist_ok=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def loadwav(b):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)
        sr, y = wavfile.read(io.BytesIO(b))
    bits = y.dtype.itemsize * 8
    x = y.astype(float)
    if y.dtype.kind == "i":
        x /= 2 ** (bits - 1)
    if y.dtype.kind == "u":
        x = x / (2 ** (bits - 1)) - 1
    ch = 1 if x.ndim == 1 else x.shape[1]
    if ch > 1:
        x = x.mean(1)
    return sr, x.reshape(-1), ch, bits


def praat_features(x, sr):
    out = {
        "praat_hz": np.nan,
        "praat_voiced_frames": 0,
        "praat_iqr_hz": np.nan,
        "praat_hnr_db": np.nan,
        **{"burg_f%d_hz" % i: np.nan for i in range(1, 5)},
    }
    if len(x) < sr * 0.08 or np.max(abs(x)) == 0:
        return out
    s = pm.Sound(x, sr)
    p = s.to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=800)
    y = p.selected_array["frequency"]
    keep = y > 0
    if keep.sum() < 3:
        return out
    out.update(
        praat_hz=np.median(y[keep]),
        praat_voiced_frames=int(keep.sum()),
        praat_iqr_hz=np.ptp(np.percentile(y[keep], [25, 75])),
    )
    h = s.to_harmonicity_cc(time_step=0.01, minimum_pitch=75)
    good = h.values[0] > -199
    if good.any():
        out["praat_hnr_db"] = np.median(h.values[0][good])
    # Descriptive LPC resonance candidates. Untuned, not anatomical ground truth.
    f = s.to_formant_burg(
        time_step=0.01,
        maximum_formant=4500,
        max_number_of_formants=5,
        window_length=0.025,
        pre_emphasis_from=50,
    )
    for j in range(1, 5):
        vals = np.array([f.get_value_at_time(j, ts) for ts in p.xs()[keep]])
        if np.isfinite(vals).sum() >= 3:
            out["burg_f%d_hz" % j] = np.nanmedian(vals)
    return out


def work(item):
    meta, b = item
    sr, x, ch, bits = loadwav(b)
    nz = np.flatnonzero(x)
    trimmed = x[nz[0] : nz[-1] + 1] if len(nz) else x
    d = analyze(x, sr)
    s = praat_features(x, sr)
    # Raw pitch tracker disagreement uses only calls for which both return values.
    delta = abs(12 * np.log2(s["praat_hz"] / d["f0_hz"]))
    f0ok = not any(d[k] for k in ["flag_weak_voicing", "flag_pitch_jumps", "flag_pitch_boundary"])
    return dict(
        **meta,
        sr=sr,
        channels=ch,
        storage_bits=bits,
        pcm_trim_sha256=sha(str(sr).encode() + trimmed.astype("<f8").tobytes()),
        **d,
        **s,
        pitch_gap_st=delta,
        pitch_qc_pass=int(f0ok and np.isfinite(delta)),
        pitch_agree_qc=int(f0ok and delta <= 1),
    )


def load_uk():
    rows = []
    goats = []
    for split in ("train_raw", "test_raw", "pig_family_heldout"):
        for batch in pq.ParquetFile(data / (split + ".parquet")).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                wav = row["audio"]["bytes"]
                digest = sha(wav)
                assert digest == row["audio_sha256"]
                meta = dict(
                    file=row["audio_filename"],
                    animal_id=str(row["animal_id"]),
                    context=row["context_code"],
                    split=split,
                    sha256=digest,
                )
                rows.append(
                    dict(
                        **meta,
                        species=row["species"],
                        valence=row["valence"],
                        metadata_status=row["metadata_join_status"],
                        calltype=row["call_type"],
                        source_rate=row["sample_rate_hz"],
                        source_seconds=row["duration_sec"],
                        source_rms=row["rms_energy"],
                    )
                )
                if row["species"] == "Goat":
                    goats.append((meta, wav))
    m = pd.DataFrame(rows)
    m.to_csv(out / "Ungulate_manifest.csv", index=False)
    a = m.groupby("sha256").agg(
        n=("file", "size"),
        ids=("animal_id", "nunique"),
        splits=("split", "nunique"),
        contexts=("context", "nunique"),
        valences=("valence", "nunique"),
        species=("species", "first"),
    )
    a[a.n > 1].to_csv(out / "Ungulate_repeated_hashes.csv")
    print(
        "Ungulate audit",
        len(m),
        len(a),
        (a.n > 1).sum(),
        (a.splits > 1).sum(),
        (a.valences > 1).sum(),
        flush=True,
    )
    return goats


def load_it(path):
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    print("Italian archive MD5", md5)
    items = []
    with zipfile.ZipFile(path) as z:
        for f in z.infolist():
            n = f.filename
            if "__MACOSX" in n or Path(n).name.startswith("._") or not n.lower().endswith(".wav"):
                continue
            b = z.read(f)
            parts = n.replace("\\", "/").split("/")
            split = next(
                (
                    p.lower()
                    for p in parts[:-1]
                    if p.lower() in ("train", "training", "test", "testing", "validation")
                ),
                "unknown",
            )
            meta = dict(file=n, animal_id="", context=parts[-2], split=split, sha256=sha(b))
            items.append((meta, b))
    if not items:
        raise ValueError("No actual WAV members")
    return items


def run(tag, items, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        m = pd.DataFrame(ex.map(work, items, chunksize=10))
    m.to_csv(out / (tag + "_calls.csv"), index=False)
    print(
        tag,
        len(m),
        m.shape,
        m.groupby(["context", "split"]).size(),
        m.sr.value_counts(),
        m.filter(like="flag_").sum(),
        m["pitch_qc_pass"].sum(),
        m["pitch_agree_qc"].sum(),
        flush=True,
    )
    if tag == "UK":
        info = pd.read_csv(out / "Ungulate_manifest.csv").set_index("file")
        assert (
            np.max(
                np.abs(10 ** (m.rms_dbfs.to_numpy() / 20) - info.loc[m.file].source_rms.to_numpy())
            )
            < 1e-6
        )
        assert (
            np.max(np.abs(m.clip_s.to_numpy() - info.loc[m.file].source_seconds.to_numpy())) < 1e-6
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--uk", action="store_true")
    ap.add_argument("--italy", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.uk:
        run("UK", load_uk(), args.workers)
    if args.italy:
        run("IT", load_it(args.italy), args.workers)
