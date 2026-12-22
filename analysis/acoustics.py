"""Clip-level goat audio descriptors, NumPy and SciPy only.

Pass the ORIGINAL mono, full-scale floating point waveform to analyze(data, sr).
No recording, identity, label, path, metadata or other calls are used to set
parameters. Empty, nonfinite or entirely silent inputs have missing acoustics.
QC flags are review prompts. They do not automatically remove any recording.

Definitions
-----------
* clip_s and rms_dbfs include all original samples. nonzero_s counts nonzero
  samples, support_s trims only exact zero runs at both ends, and zero_frac /
  edge_zero_frac distinguish all zeros from those at the edges. clip_frac
  counts |x| >= 0.999 (near full scale, a warning, not proof of clipping).
* After trimming, polyphase resampling to 16 kHz puts bandwidths on a common
  scale where possible. flag_low_sr marks input rates below 16 kHz. All dB
  levels are relative to amplitude 1, not calibrated sound pressure.
* Disjoint 10 ms cells are active if RMS >= the larger of -100 dBFS and
  (95th percentile cell RMS minus 20 dB). Duration fractions use the trimmed
  signal for activity and the active signal for voicing. active_s is a proxy
  for acoustic activity that can include noise or multiple animals. floor_gap_db
  is p95 minus p10 of cell RMS in dB, NOT an SNR estimate. Cells do not bridge
  gaps for amplitude or pitch change. amp_iqr_db and amp_change_db describe
  the IQR and median absolute 10 ms step of active-cell RMS in dB. zcr is
  sign changes divided by the number of adjacent samples within active cells.
* For each active cell, take a centered 40 ms frame, filling missing edge
  samples with zeros only for spectral estimation. Remove the mean and take
  the Hann-windowed 1024-point power spectrum over 75-7500 Hz. centroid_hz,
  rolloff85_hz (85% power), entropy (Shannon / log bin count) and flatness
  (geometric / arithmetic mean power) are medians of frame values. MFCCs are
  means and population SDs of coefficients 1-13, excluding energy coefficient
  0, computed via 40 unit-area triangular filters equally spaced in HTK mel,
  natural logarithms, then orthonormal type-II DCT.
* For f0 only, bandpass 60-2000 Hz via second-order Butterworth design,
  forward/backward. Use complete active 40 ms frames only. The normalized
  square-difference function is twice the autocorrelation divided by the sum
  of the two overlapping segment energies, computed over 75-800 Hz. Choose
  the earliest local maximum >= 0.60 and >= 90% of the highest local peak.
  Interpolate its lag quadratically. Three consecutive accepted frames are
  required for any pitch summary. Descriptors use frames in such runs.
  F0 values and IQR in Hz, p90/p10 span and median absolute 10 ms change in
  semitones. pitch_jump_frac is the proportion of adjacent changes > 6
  semitones. periodicity is the median normalized peak. hnr_db is the
  corresponding periodic/residual proxy 10 log10(r/(1-r)), not Praat HNR.
  Voiced time is the sum of accepted hop durations, not overlapping windows.
  No pitch imputation. Polyphony and strong harmonics may yield octave errors.
* No inference of mouth state, formants, clinical status, cause of the call or
  source separation. This module measures recordings, not individual anatomy.
"""

from math import gcd

import numpy as np
from scipy import fft, signal

FS = 16000
HOP = 160
FRAME = 640
NFFT = 1024
F0_MIN, F0_MAX = 75.0, 800.0
LAG0, LAG1 = int(FS / F0_MAX), int(FS / F0_MIN)
AC_LEN = fft.next_fast_len(FRAME + LAG1 + 1, real=True)
_WINDOW = np.hanning(FRAME)
_BANDPASS = signal.butter(2, [60, 2000], btype="bandpass", fs=FS, output="sos")
_F_ALL = fft.rfftfreq(NFFT, d=1 / FS)
_BAND = slice(np.searchsorted(_F_ALL, 75), np.searchsorted(_F_ALL, 7500, side="right"))
_F = _F_ALL[_BAND]
_MEL_HZ = 700 * np.expm1(np.linspace(np.log1p(75 / 700), np.log1p(7500 / 700), 42))
_LO, _MID, _HI = _MEL_HZ[:-2], _MEL_HZ[1:-1], _MEL_HZ[2:]
_MEL = np.maximum(
    0, np.minimum((_F[:, None] - _LO) / (_MID - _LO), (_HI - _F[:, None]) / (_HI - _MID))
)
_MEL /= _MEL.sum(axis=0)

_KEYS = """clip_s nonzero_s support_s zero_frac edge_zero_frac clip_frac
peak_abs rms_dbfs active_dbfs floor_gap_db active_s voiced_s active_frac
voiced_frac amp_iqr_db amp_change_db zcr centroid_hz rolloff85_hz entropy
flatness f0_hz f0_iqr_hz f0_change_st f0_span_st periodicity hnr_db
pitch_jump_frac f0_edge_frac""".split()
_COEFS = [f"mfcc{i:02d}" for i in range(1, 14)]
_KEYS += _COEFS + [c + "_sd" for c in _COEFS]
_FLAGS = """flag_empty flag_nonfinite flag_silent flag_low_sr flag_near_rail
flag_short_active flag_weak_voicing flag_pitch_jumps flag_pitch_boundary""".split()


def _db(rms):
    return 20 * np.log10(np.maximum(rms, 1e-12))


def _summarize_spectrum(frames, out):
    """One power spectrum per active cell. Exclude frames without band power."""
    frames = frames - frames.mean(axis=1, keepdims=True)
    p = np.abs(fft.rfft(frames * _WINDOW, n=NFFT, axis=1, workers=1)[:, _BAND]) ** 2
    p = p[p.sum(axis=1) > 1e-24]
    if len(p) == 0:
        return
    # Normalize spectra separately to keep loud frames from dominating.
    p /= p.sum(axis=1, keepdims=True)
    lp = np.log(np.maximum(p, 1e-24))
    out["centroid_hz"] = np.median((p * _F).sum(axis=1))
    out["rolloff85_hz"] = np.median(_F[(p.cumsum(axis=1) >= 0.85).argmax(axis=1)])
    out["entropy"] = np.median(-(p * lp).sum(axis=1) / np.log(len(_F)))
    out["flatness"] = np.median(np.exp(lp.mean(axis=1)) * len(_F))
    # einsum avoids starting large thread pools for these small filterbanks.
    bands = np.einsum("ij,jk->ik", p, _MEL, optimize=False)
    coeff = fft.dct(np.log(np.maximum(bands, 1e-24)), norm="ortho", type=2, axis=1, workers=1)[
        :, 1:14
    ]
    for name, mean, sd in zip(_COEFS, coeff.mean(axis=0), coeff.std(axis=0)):
        out[name], out[name + "_sd"] = mean, sd


def _pitch(frames):
    """Return pitch and periodicity of candidate frames, with NaNs for unvoiced."""
    x = frames - frames.mean(axis=1, keepdims=True)
    z = fft.rfft(x, n=AC_LEN, axis=1, workers=1)
    ac = fft.irfft(z.real**2 + z.imag**2, n=AC_LEN, axis=1, workers=1)
    prefix = np.pad(np.cumsum(x * x, axis=1), ((0, 0), (1, 0)))
    lag = np.arange(LAG0 - 1, LAG1 + 2)
    denom = prefix[:, FRAME - lag] + (prefix[:, -1:] - prefix[:, lag])
    r = np.clip(2 * ac[:, lag] / np.maximum(denom, 1e-18), -1, 1)
    left, mid, right = r[:, :-2], r[:, 1:-1], r[:, 2:]
    peaks = np.where((mid >= left) & (mid > right), mid, -1.0)
    passed = peaks >= np.maximum(0.6, 0.90 * peaks.max(axis=1, keepdims=True))
    rows = np.arange(len(frames))
    col = passed.argmax(axis=1)
    a, b, c = left[rows, col], mid[rows, col], right[rows, col]
    offset = np.clip(0.5 * (c - a) / np.maximum(2 * b - a - c, 1e-12), -0.5, 0.5)
    f0 = FS / (LAG0 + col + offset)
    ok = passed.any(axis=1) & (f0 >= F0_MIN) & (f0 <= F0_MAX)
    return np.where(ok, f0, np.nan), np.where(ok, b, np.nan)


def analyze(data, sr):
    """Compute a flat, CSV-ready mapping from one original mono float waveform.

    Use scale 1 for full-scale audio. Convert stereo and integer PCM before
    calling. Invalid dimensions, integer PCM and invalid rates raise errors.
    Every other recording yields the same keys. Missing measurements are NaN.
    """
    x = np.asarray(data)
    if x.ndim != 1 or not np.issubdtype(x.dtype, np.floating):
        raise ValueError("Expected a mono floating-point waveform, full scale 1.")
    if int(sr) != sr or sr <= 0:
        raise ValueError("Sample rate must be a positive integer.")
    sr = int(sr)
    x = x.astype(np.float64, copy=False)
    out = dict.fromkeys(_KEYS, float("nan"))
    out.update(dict.fromkeys(_FLAGS, 0))
    out["clip_s"] = len(x) / sr
    out["flag_low_sr"] = int(sr < FS)
    if len(x) == 0:
        out["flag_empty"] = 1
        return out
    if not np.isfinite(x).all():
        out["flag_nonfinite"] = 1
        return out
    ax = np.abs(x)
    out["peak_abs"] = float(ax.max())
    out["clip_frac"] = float(np.mean(ax >= 0.999))
    out["flag_near_rail"] = int(out["clip_frac"] > 0)
    nz = np.flatnonzero(x)
    out["nonzero_s"] = len(nz) / sr
    out["zero_frac"] = 1 - len(nz) / len(x)
    out["active_s"] = out["voiced_s"] = 0.0
    if not len(nz):
        out.update(flag_silent=1, support_s=0.0, edge_zero_frac=1.0)
        return out
    out["rms_dbfs"] = float(_db(np.sqrt(np.mean(x * x))))
    support = x[nz[0] : nz[-1] + 1]
    out["support_s"] = len(support) / sr
    out["edge_zero_frac"] = 1 - len(support) / len(x)
    if sr != FS:
        g = gcd(sr, FS)
        y = signal.resample_poly(support, FS // g, sr // g)
    else:
        y = support
    n = len(y)
    n_bins = (n + HOP - 1) // HOP
    cells = np.pad(y, (0, n_bins * HOP - n)).reshape(n_bins, HOP)
    lengths = np.full(n_bins, HOP)
    lengths[-1] = n - (n_bins - 1) * HOP
    power = np.sum(cells * cells, axis=1)
    rms = np.sqrt(power / lengths)
    lo, hi = np.percentile(rms, [10, 95])
    active = rms >= max(1e-5, hi / 10)
    dur = lengths[active].sum()
    out["floor_gap_db"] = float(_db(hi) - _db(lo))
    out["active_frac"] = float(dur / n)
    out["active_s"] = out["active_frac"] * out["support_s"]
    out["flag_short_active"] = int(out["active_s"] < 0.1)
    out["flag_weak_voicing"] = 1
    if not dur:
        return out
    out["active_dbfs"] = np.float64(_db(np.sqrt(power[active].sum() / dur)))
    levels = _db(rms)
    out["amp_iqr_db"] = np.diff(np.percentile(levels[active], [25, 75]))[0]
    adj = active[:-1] & active[1:]
    if adj.any():
        out["amp_change_db"] = np.median(np.abs(np.diff(levels)[adj]))
    count = dur - active.sum()
    if count:
        signs = np.signbit(cells[active])
        zchanges = signs[:, 1:] != signs[:, :-1]
        if active[-1]:
            zchanges[-1, lengths[-1] - 1 :] = False
        out["zcr"] = zchanges.sum() / count

    first = (FRAME - HOP) // 2
    starts = np.arange(n_bins) * HOP - first
    padded = np.pad(y, (first, first + n_bins * HOP - n))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]
    _summarize_spectrum(frames[active], out)

    complete = active & (starts >= 0) & (starts + FRAME <= n)
    voiced = np.zeros(n_bins, dtype=bool)
    if complete.sum() >= 3:
        b = signal.sosfiltfilt(_BANDPASS, y)
        bp = np.lib.stride_tricks.sliding_window_view(b, FRAME)[starts[complete]]
        f0 = np.full(n_bins, np.nan)
        periodicity = np.full(n_bins, np.nan)
        f0[complete], periodicity[complete] = _pitch(bp)
        # Keep every point belonging to at least one run of three frames.
        valid = np.isfinite(f0)
        run = valid[:-2] & valid[1:-1] & valid[2:]
        voiced[:-2] |= run
        voiced[1:-1] |= run
        voiced[2:] |= run
    v_dur = lengths[voiced].sum()
    out["voiced_s"] = v_dur / n * out["support_s"]
    out["voiced_frac"] = v_dur / dur
    out["flag_weak_voicing"] = int(out["voiced_frac"] < 0.3 or out["voiced_s"] < 0.1)
    if voiced.any():
        p10, q1, median, q3, p90 = np.percentile(f0[voiced], [10, 25, 50, 75, 90])
        out["f0_hz"] = median
        out["f0_iqr_hz"] = q3 - q1
        out["f0_span_st"] = 12 * np.log2(p90 / p10)
        changes = np.abs(12 * np.diff(np.log2(f0)))[voiced[:-1] & voiced[1:]]
        out["f0_change_st"] = np.median(changes)
        out["pitch_jump_frac"] = np.mean(changes > 6)
        out["flag_pitch_jumps"] = int(out["pitch_jump_frac"] > 0.1)
        out["f0_edge_frac"] = np.mean((f0[voiced] < F0_MIN * 1.05) | (f0[voiced] > F0_MAX * 0.95))
        out["flag_pitch_boundary"] = int(out["f0_edge_frac"] > 0.1)
        r = np.median(periodicity[voiced])
        out["periodicity"] = r
        out["hnr_db"] = 10 * np.log10(r / max(1 - r, 1e-6))
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in out.items()}
