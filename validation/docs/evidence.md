# Phases 36 and 37 · Source review and outstanding evidence

Reviewed 23 December 2026. This targeted search covered original archive records, project publications, data repositories and studies using separation, social isolation or emotional context in goats. A missing entry below is not proof that a recording or annotation does not exist. The review found no qualifying public release for either check. No subject-level outcome was inferred from a study abstract.

## Phase 36 · Can the background alone distinguish conditions?

The aim is to test actual background audio from the same recordings. It must be possible to verify call absence, retain one common feature pipeline and split by source group before testing. Silent samples, low-amplitude frames, clip edges and weak pitch estimates can include padding, overlap, echoes or call tails. Each is an unreliable label for ambient sound.

| Source | Material located | Eligibility |
|---|---|---|
| [VOCAPRA Goat Bleatings](https://zenodo.org/records/7530401) · [ZIP](https://zenodo.org/records/7530401/files/goat_bleatings.zip?download=1) | 4,147 two-second WAVs from four farms. The record lists the ZIP with MD5 `781f02500d82ed8a0d90fdb97dc46cdf`. | Archive of vocalizations. No reviewed call-free timestamp table was verified. |
| [Milan VOCAPRA filter study](https://air.unimi.it/handle/2434/939174) | Investigators classified 150 tracks by the dominant sound. Sixty fell into the noise category. | A noise-dominant track may contain calls. A public filename and interval mapping to the 4,147 files was not verified. |
| [Lefèvre, Sypherd and Briefer data](https://zenodo.org/records/14636641) · [study](https://doi.org/10.1016/j.isci.2025.111834) | SoundsDatabase.zip and Data S1 document extracted contact calls, contexts and individual IDs across species. | Call metadata and quality screening do not supply confirmed call-free intervals. |
| [OpenFARM release used here](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) | 361 goat files in the [UK input table](../../results/UK_calls.csv). | Match to the exact recording hash and time origin before applying any external timestamp. |

**Product delivered.** The [review kit](../screening/README.md) contains a [source key](../screening/manifest.csv) and a [blank worklist](../screening/worklist.csv). The 4,508 paths give 4,493 unique file hashes. All 15 duplicate pairs were Italian. Byte-level uniqueness does not remove partial audio overlap. The key is public for reproducibility. Reviewers should receive only blind IDs and matching audio before adjudication.

Use independent reviews, retain uncertain labels, adjudicate disagreements and record usable duration and exclusion rates by class and group. Use only recorded unpadded ambience for the comparison. If clips lack sufficient ambience, the test remains unidentified. Report whether accepted recordings still represent both conditions within the relevant source and animal groups. Predefine the outcome, matched duration, split design and label-lock rule before fitting a model. There is **no background-only classifier score** in this release.

## Phase 37 · Does a biological signal transfer to new goats?

A candidate must include a demonstrably independent set of goats, individual identifiers, labels for isolation and a named comparator, and call audio or compatible call-level acoustic measurements linked to each ID and context. The archive must support a usable number of animals and held-out evaluation. For a direct replication of the UK comparison the control must be food frustration. Other named controls change the question. Check provenance, consent or access terms, recording lineage and potential reuse before any fit.

| Candidate | Why it was not used |
|---|---|
| [Kannan et al., social isolation and visual contact](https://pubmed.ncbi.nlm.nih.gov/33959763/) | Reports vocalization frequency ranks across groups. No verified public caller-linked acoustic comparison was located. |
| [Swedish isolation and arena study](https://doi.org/10.3390/ani11020575) · [supplement](https://www.mdpi.com/2076-2615/11/2/575/s1) | Relevant behavior and vocalization counts. Counts do not establish measured acoustic features for individual calls. |
| [Janicka et al., human or conspecific presence](https://doi.org/10.1016/j.animal.2026.101952) | The publication says data are available on request. The presence and linkage of audio, IDs, comparator conditions and recording-level metadata remain unverified. |
| [Dryad cross-modal recognition study](https://doi.org/10.5061/dryad.gp8ck) | The listed playback response file does not document the required production contexts and caller-linked recordings. |
| [Species-independent animal vocalization analysis](https://doi.org/10.1038/s41598-025-14323-2) | Uses the published seven-species database. An analysis of the same collection is not independent evidence. |

The [intake schema](../screening/independent.csv) is header-only. Use a stable study and recording key, verified individual ID, documented behavioral context, comparator definition, recording location, session information where available and a link to audio or measured features. Preserve missing metadata explicitly. Exclude overlaps with both existing sources. Specify the transfer endpoint and analysis before viewing held-out outcomes. No cross-domain validation experiment in Phase 41 counts as an additional goat archive.
