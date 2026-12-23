# Phase 36 | Blinded background review kit

**No annotations have been collected in this kit.** It schedules human review of real recordings. Every field beyond the blind ID starts empty. No interval, class or control result is inferred from silence, padding or signal energy.

## Reproduce

Run `node validation/screening/build.mjs` from the repository root. The script creates missing CSVs, checks existing copies and refuses to overwrite differences. The published inputs use unquoted fields. The reader stops on changes that would need a full CSV parser.

| Input | Git blob | Paths | Distinct file SHA-256 values |
| --- | --- | ---: | ---: |
| [Italy](../../results/IT_groups.csv) | `5a1a751a28ee65e29d644669075cf3a9548cb74a` | 4,147 | 4,132 |
| [UK](../../results/UK_calls.csv) | `55fab2e06766bd7a471602859f1416865148c344` | 361 | 361 |

The [coordinator key](manifest.csv) retains all 4,508 paths. Fifteen Italian pairs share a file digest, with no shared file digests between archives. The [blank worklist](worklist.csv) has 4,493 unique blind IDs. Sorting full SHA-256 values lexicographically gives a reproducible pseudorandom review order. Rank determines the ID within this inventory version. Freeze the key before starting. Changing inventories may reassign IDs. These counts use published hashes. Thresholding, trimming and audio re-encoding play no part in deduplication.

## Conduct review

1. A coordinator should obtain both original archives under their terms, match paths to local files, and verify SHA-256 against the key before assigning material. Resolve mismatches before proceeding. Supply one anonymized listening copy per ID, e.g. `B0001.wav`, preserving samples, duration and time origin. Remove identifying filenames and metadata from the review interface. Keep audio and completed review files outside the public repository.
2. Give two independent reviewers separate copies of the worklist and anonymized audio only. Withhold the key, study labels, model outputs and each other's decisions. The public mapping allows lookup and recordings can reveal their origins. This procedure masks metadata but cannot guarantee complete blinding.
3. Agree in advance on interval length rules, quality criteria, timing tolerance and adjudication. Inspect the whole clip by ear and spectrogram. Record a reviewer code, start and end in seconds from file onset (start inclusive, end exclusive), call presence (`present`, `absent`, `uncertain`), usable background (`yes`, `no`, `uncertain`) and notes. Repeat IDs on additional rows for multiple intervals. Document clips without usable intervals and reasons. Keep incomplete assessments blank.
4. Only mark usable background for genuine recorded ambience with no discernible calls, including faint or overlapping calls. Reject digital padding, ambiguous intervals and obvious call tails. Resolve disagreement through independent adjudication. Retain both original reviews, record timing agreement and interval coverage, and lock decisions before restoring context labels.
5. Rejoin by blind ID without counting repeated files as independent observations. Different digests can still encode the same sound. Preserve linked recording groups and UK animal IDs in subsequent splitting and analysis. Report availability by context and group before testing background effects. If adequate intervals are absent, that test remains unresolved.
