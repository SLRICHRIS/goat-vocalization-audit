# Measurement and statistics dictionary

[Study overview](../) · [Reproduction instructions](REPRODUCING.md) · [Results directory](../results/)

## How to read a row

The [Italian](../results/IT_calls.csv) and [UK](../results/UK_calls.csv) call tables have the same columns. One row represents one source WAV. A recording can contain background sound, more than one vocalization or material that also occurs in another file. A blank numeric cell means the measurement was unavailable. Counts can therefore differ by feature.

| Field | Meaning |
| --- | --- |
| `file`, `context`, `split` | Source filename or archive path, original label and partition. Keep the study identifier when joining the two archives. Use `file` within a study because distinct rows can share a hash. |
| `animal_id` | Supplied UK caller ID. Italian rows have no verified ID. |
| `sha256` | Digest of the complete original WAV bytes. This stays unchanged in the excerpt tables. |
| `sr`, `channels`, `storage_bits` | Sampling frequency in Hz, number of channels and decoded sample storage width. The source WAVs are mono 16-bit PCM. |
| `pcm_trim_sha256` | Digest of the sample rate as text followed by the decoded mono samples as little-endian 64-bit floats after trimming exact zeros from both ends. This describes the signal currently being measured. |

The [Italian](../results/IT_peak350.csv) and [UK](../results/UK_peak350.csv) **peak350** tables rerun the measurements on the contiguous 5,600 samples with the highest summed squared amplitude after conversion to 16 kHz. The first maximum wins a tie. The interval begins at zero-based `start_sample_16k` and ends just before `end_sample_16k`. The excerpt uses floating-point storage, so its reported bit width differs from that of the source. Equal duration controls one recording difference. It leaves the choice of microphone, location, background and caller unresolved.

[Decoding and Praat](../analysis/extract.py) · [Window selection](../analysis/fixed_window.py) · [Acoustic calculations](../analysis/acoustics.py)

## Time, amplitude and activity

The computation removes only leading and trailing runs of exact zeros before resampling the supported signal to 16 kHz. A 10 ms cell is active when its root mean square (RMS) amplitude reaches the larger of −100 dBFS and 20 dB below the 95th percentile of cell RMS. The final partial cell contributes its actual duration. Digital levels use amplitude 1 as full scale. They cannot establish absolute sound pressure.

| Field | Measurement |
| --- | --- |
| `clip_s`, `nonzero_s`, `support_s` | Whole duration, count of nonzero samples divided by sampling rate, and duration between first and last nonzero samples inclusive, all in seconds. |
| `zero_frac`, `edge_zero_frac` | Fractions of samples equal to zero anywhere and in the two edge runs respectively. |
| `peak_abs`, `clip_frac` | Largest absolute amplitude and fraction with absolute amplitude at least 0.999. A high peak alone cannot confirm clipping. |
| `rms_dbfs`, `active_dbfs` | RMS level over the complete input and over active samples respectively. |
| `floor_gap_db` | Difference between the 95th and 10th percentiles of cell RMS in dB. It measures level spread without separating signal and noise. |
| `active_s`, `active_frac` | Active duration in seconds and fraction of supported duration. |
| `voiced_s`, `voiced_frac` | Duration of accepted pitch steps in seconds and fraction of active duration. Overlapping analysis windows contribute only their step duration. |
| `amp_iqr_db`, `amp_change_db` | Interquartile range of active-cell levels and median absolute change between adjacent active cells, in dB. |
| `zcr` | Fraction of adjacent sample pairs with a sign change within active cells. |

## Spectral shape and modulation

Each active cell supplies a centred 40 ms frame. For spectra, the code fills missing edge samples with zeros, removes the frame mean, applies a Hann window and computes a 1,024-point Fourier transform. Power is normalised separately within each frame over 75–7,500 Hz. The first four descriptors below are medians across frames.

| Field | Measurement |
| --- | --- |
| `centroid_hz` | Power-weighted mean frequency. This captures where spectral energy is concentrated, which can differ from pitch. |
| `rolloff85_hz` | Lowest frequency reaching 85% of cumulative power. |
| `entropy` | Shannon entropy divided by the logarithm of the number of frequency bins. |
| `flatness` | Geometric mean divided by arithmetic mean of spectral power. |
| `mfcc01` … `mfcc13` and corresponding `_sd` | Means and population standard deviations of mel-frequency cepstral coefficients 1–13. The calculation uses 40 triangular mel filters, natural logs and an orthonormal type-II cosine transform. Coefficient zero is excluded. |
| `fast_AM_share` | In the [supplementary excerpt table](../results/envelope_350ms.csv), 30–150 Hz power divided by 2–200 Hz power in the [Hilbert amplitude envelope](../analysis/envelope.py). Goat perception and arousal cannot be inferred from this ratio. |

## Pitch and quality checks

Both estimators search 75–800 Hz in 10 ms steps. The **normalised square difference function (NSDF)** uses complete active 40 ms frames after 60–2,000 Hz filtering. It chooses the first local peak reaching both 0.60 and 90% of the highest peak, refines the lag quadratically and requires runs of at least three accepted frames. **Praat** uses autocorrelation at the input sampling rate and requires at least three voiced frames. Agreement is a reproducibility check. Both estimates can be wrong.

| Field | Measurement |
| --- | --- |
| `f0_hz`, `f0_iqr_hz` | NSDF median fundamental frequency and interquartile range, in Hz. |
| `f0_span_st`, `f0_change_st` | Pitch span from the 10th to the 90th percentile and median absolute step between adjacent voiced frames, in semitones. A change from frequency A to B is 12 log₂(B/A). |
| `pitch_jump_frac`, `f0_edge_frac` | Fraction of adjacent voiced steps larger than six semitones and fraction of voiced frames below 78.75 Hz or above 760 Hz. |
| `periodicity`, `hnr_db` | Median accepted NSDF peak r and its harmonicity proxy, 10 log₁₀(r / max(1 − r, 0.000001)). |
| `praat_hz`, `praat_iqr_hz`, `praat_voiced_frames` | Praat median pitch, interquartile range and retained frame count. Counts below the minimum are recorded as zero. |
| `praat_hnr_db` | Median valid Praat cross-correlation harmonicity in dB, computed separately from the NSDF proxy. |
| `burg_f1_hz` … `burg_f4_hz` | Median Burg resonance candidates at Praat voiced times, requiring at least three finite estimates each. A fixed 4,500 Hz ceiling and 25 ms window make these exploratory acoustic descriptors. |
| `pitch_gap_st` | Absolute difference in semitones between the two median pitch estimates. |

The [quality audit](../results/quality_audit.csv) reports how many files meet each condition by study, window and context. Flags may overlap.

| Flag or filter | Rule when equal to 1 |
| --- | --- |
| `flag_empty`, `flag_nonfinite`, `flag_silent` | Empty signal, any nonfinite sample or an all-zero signal respectively. |
| `flag_low_sr`, `flag_near_rail`, `flag_short_active` | Input below 16 kHz, any absolute amplitude ≥ 0.999 or activity under 0.10 s respectively. |
| `flag_weak_voicing` | Less than 0.10 s voiced or less than 30% of active duration voiced. |
| `flag_pitch_jumps`, `flag_pitch_boundary` | More than 10% large steps or more than 10% boundary frames respectively. |
| `pitch_qc_pass` | Both estimates exist and the weak-voicing, jump and boundary flags are all clear. Counted as `clean`. |
| `pitch_agree_qc` | Passed the preceding check and the pitch gap is at most one semitone. Counted as `strict`. |

In the audit, `valid_ac` counts NSDF values, `valid_praat` counts Praat values and `valid_both` counts their intersection. `agree` counts gaps ≤ 1 semitone and `gap_ge10` counts gaps ≥ 10 semitones among jointly measured files. Dividing by `valid_both` answers a different question from dividing by all `files`.

## How the derived results are calculated

### Overlap and grouping

- [Italian pair records](../results/IT_integrity_pairs.csv) distinguish identical WAV bytes (`exact_wav`), a sample-verified nonconstant run of at least 4,000 samples at 16 kHz, and whole-waveform similarity. Run starts are zero-based. Count distinct affected test files when estimating exposure because a file can match multiple training clips.
- [Italian folds](../results/IT_groups.csv) use a `stem` obtained by removing the final `.s<number>.wav` from the basename. The [grouping procedure](../analysis/group_audit.py) joins stems connected by a verified run or absolute whole-recording correlation ≥ 0.95 into a `linked_group`, then assigns that group to one `group_fold`. These are candidate splits for future evaluation. Animal identity remains unknown.
- The [UK screening table](../results/UK_near_duplicates.csv) reports candidates selected at 4 kHz and checked at 44.1 kHz. `contained_flag` requires absolute Pearson correlation ≥ 0.999 between file B and a full-length matching interval inside A. The [UK](../analysis/near_duplicates.py) and [Italian](../analysis/italy_integrity.py) screens have different sensitivity.

### Comparisons and matching

- The [contrast tables](../analysis/compare.py) use `diff` = median A minus median B and `cliffs_delta` = fraction of A–B pairs with A greater minus fraction with B greater. A is Italy for [cross-study isolation](../results/isolation_between_studies.csv) and isolation for within-study comparisons. `MACRO_7` averages seven Italian context effects equally. `MEAN` averages eligible UK goat effects equally.
- [Maps and correlations](../analysis/patterns.py) use separate fits for each study. PCA and UMAP use 14 standardised features on complete rows, comprising active time, both amplitude variation measures, zero-crossing rate, centroid, rolloff, entropy, flatness and MFCCs 1–6. Spearman `rho` uses pairwise available measurements with count `n`.
- [Matching](../analysis/linkage.py) compares medians on those same 14 features using Euclidean distance scaled by the reference calls’ standard deviations. [Results](../results/linkage_results.csv) give observed and expected hits. `tail_probability` is the exact fraction of reference label assignments yielding at least as many hits, conditional on the observed nearest candidates. The separate [file-level diagnostic](../analysis/sensitivity.py) excludes only exact Italian test copies and uses a different candidate pool.

### UK inference and reference tests

- [Paired tests](../results/UK_paired_tests.csv) subtract the right context median from the left within each goat. `median_diff` gives equal weight to each eligible goat. `sign_p` is a two-sided exact binomial test excluding ties. `low`, `high` and `coverage` describe the central order-statistic interval with at least 95% coverage. A blank pair of bounds indicates insufficient goats for finite limits. `holm8` adjusts eight features per contrast and `holm24` adjusts all three contrasts together within a sample. Additional Praat pitch rows are outside these families.
- [Consistency](../results/UK_consistency.csv) uses the complete goat-by-context grid of medians. `icc_c1` is (caller mean square − residual mean square) / (caller mean square + 2 × residual mean square), with F-based 95% limits. The `_pct` fields partition observed sums of squares. The [mixed models](../results/UK_mixed.csv) estimate caller random-intercept variance and differences relative to frustration by restricted maximum likelihood. These analyses have different units and weighting.
- [Reference rankings](../results/UK_reference_tests.csv) average over ordered pairs of distinct goats. Each pair contributes the fraction of all cross-context call combinations in which the isolation call has lower pitch, with half credit for ties. `raw` and `population` coincide because subtracting a common offset preserves ranks. `own` subtracts each goat’s median anticipation pitch in semitones. `gain` equals `own` minus `raw`. Multiply by 100 for percentage points.
- [Assignment tests](../analysis/statistics_goats.py) calculate `p_upper` across all donor permutations, including the correct mapping. `mismatch_*` summarises only mappings with every donor wrong. The [context-swap tests](../tests/checks_uk.py) instead exchange complete isolation and frustration blocks within goats, keeping references fixed. The two-sided gain test counts absolute gains at least as large as observed. Both procedures require exchangeability under their respective null hypotheses. Neither creates additional animals.
