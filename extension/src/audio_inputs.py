"""Build local, untracked model inputs from checksum-verified recordings."""

import argparse
import hashlib
import io
import urllib.request
import warnings
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from design import R, source
from scipy.io import wavfile
from scipy.signal import resample_poly

URL = "https://storage.googleapis.com/audioset/yamnet.h5"
DIGEST = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"


def mel_matrix():
    # TF-style linear-to-mel weight matrix, excluding DC.
    def mel(h):
        return 1127 * np.log1p(h / 700)

    centers = np.linspace(mel(125), mel(7500), 66)
    x = mel(np.arange(257) * 16000 / 512)[:, None]
    return torch.from_numpy(
        np.maximum(
            0,
            np.minimum(
                (x - centers[:-2]) / (centers[1:-1] - centers[:-2]),
                (centers[2:] - x) / (centers[2:] - centers[1:-1]),
            ),
        ).astype("float32")
    )


MEL = mel_matrix()


def logmel(wav):
    frames = wav.unfold(-1, 400, 160) * torch.hann_window(400)
    return (torch.fft.rfft(frames, n=512).abs() @ MEL + 0.001).log()


def patches(wav):
    # Minimum patch 96 frames. Tail padding belongs to the encoder only.
    n = 15600 + 7680 * max(0, int(np.ceil((len(wav) - 15600) / 7680)))
    s = logmel(F.pad(wav, (0, n - len(wav))))
    return s.unfold(0, 96, 48).transpose(1, 2).contiguous()


class YAMNet:
    """Frozen 1024-dimensional audio encoder, PyTorch inference using the public HDF5 weights."""

    def __init__(self, path):
        self.layers = []
        with h5py.File(path, "r") as f:
            for i in range(1, 15):
                for op in ["conv"] if i == 1 else ["depthwise_conv", "pointwise_conv"]:
                    base = f"layer{i}/{op}"
                    dep = op == "depthwise_conv"
                    w = torch.tensor(f[f"{base}/{base}/{'depthwise_' if dep else ''}kernel:0"][()])
                    w = w.permute(2, 3, 0, 1) if dep else w.permute(3, 2, 0, 1)
                    norm = f[f"{base}/bn/{base}/bn"]
                    mu, var, beta = [
                        torch.tensor(norm[k + ":0"][()])
                        for k in ["moving_mean", "moving_variance", "beta"]
                    ]
                    scale = (var + 1e-4).rsqrt()
                    stride = 2 if i in (1, 3, 5, 7, 13) and op != "pointwise_conv" else 1
                    self.layers.append(
                        (
                            (w * scale[:, None, None, None]).contiguous(),
                            beta - mu * scale,
                            stride,
                            len(w) if dep else 1,
                        )
                    )

    def __call__(self, patch):
        x = patch[:, None]
        for w, b, s, ng in self.layers:
            if w.shape[-1] == 3:
                # TensorFlow SAME padding puts any unmatched pixel on the right.
                x = F.pad(
                    x, (x.shape[-1] % 2 if s == 2 else 1, 1, x.shape[-2] % 2 if s == 2 else 1, 1)
                )
            x = F.conv2d(x, w, b, stride=s, groups=ng).relu_()
        return x.mean((2, 3))


def run(args, country, encoder):
    df = source(country)
    peak = pd.read_csv(R / f"{country}_peak350.csv").set_index("file")
    if country == "IT":
        z = zipfile.ZipFile(args.italy)
        lookup = {n.replace(chr(92), "/"): n for n in z.namelist()}

        def get(name):
            return z.read(lookup[name])
    else:
        files = {}
        for split in ("train_raw", "test_raw"):
            for batch in pq.ParquetFile(args.data / (split + ".parquet")).iter_batches(
                batch_size=32, columns=["species", "audio", "audio_filename"]
            ):
                for row in batch.to_pylist():
                    if row["species"] == "Goat":
                        files[row["audio_filename"]] = row["audio"]["bytes"]
        get = files.__getitem__
    raw = []
    features = []
    pieces = []
    counts = []
    for row in df.itertuples():
        wav = get(row.file)
        assert hashlib.sha256(wav).hexdigest() == row.sha256
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            sr, x = wavfile.read(io.BytesIO(wav))
        assert x.dtype == np.int16 and x.ndim == 1
        x = x.astype(float) / 32768
        if sr != 16000:
            x = resample_poly(x, 160, 441)
        start = int(peak.loc[row.file, "start_sample_16k"])
        seg = x[start : start + 5600]
        assert len(seg) == 5600
        raw.append(seg.astype("float32"))
        chunk = patches(torch.from_numpy(x.astype("float32")))
        pieces.append(chunk)
        counts.append(len(chunk))
        if len(pieces) >= 32 or len(raw) == len(df):
            embed = encoder(torch.cat(pieces))
            features.extend([a.mean(0).numpy() for a in embed.split(counts)])
            pieces = []
            counts = []
    if country == "IT":
        z.close()
    raw = np.stack(raw)
    assert np.isfinite(features).all() and np.shape(features) == (len(df), 1024)
    np.savez(
        args.cache / (country + ".npz"),
        raw=raw,
        spec=logmel(torch.tensor(raw)).numpy(),
        emb=np.stack(features),
        files=df.file.to_numpy(str),
    )
    print(country, raw.shape, np.shape(features), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--italy", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, default=Path("data/derived"))
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    w = args.cache / "yamnet.h5"
    if not w.is_file():
        urllib.request.urlretrieve(URL, w)
    assert hashlib.sha256(w.read_bytes()).hexdigest() == DIGEST
    torch.set_num_threads(1)
    with torch.inference_mode():
        encoder = YAMNet(w)
        for c in ["UK", "IT"]:
            run(args, c, encoder)
