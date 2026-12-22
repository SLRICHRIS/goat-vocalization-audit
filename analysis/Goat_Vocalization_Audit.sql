-- Goat vocalizations | Metadata audit | 22 December 2026
-- OpenFARM Ungulate Vocalization Valence, prepared by oliveirabruno01
-- https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/viewer
-- Source audio and metadata from Lefevre et al. https://doi.org/10.5281/zenodo.14636641
--
-- In the Data Studio SQL console, run each numbered statement separately.
-- These read-only queries use DuckDB. The five displayed subsets overlap.
-- Use train_raw + test_raw for goats. Add pig_family_heldout for all species.
-- Never append the balanced train and test subsets to these rows.
-- These queries use recorded metadata. Verify the original files separately.
-- A SHA-256 match here is a match of supplied fields, not a waveform comparison.
-- This audit does not apply to the separate Italian VOCAPRA archive.

-- 1. How many calls did each UK goat contribute in each condition?
-- The snapshot has 19 IDs and 361 calls. Check that all three columns sum to calls.
WITH goats AS (
    SELECT animal_id, context_code FROM train_raw WHERE species = 'Goat'
    UNION ALL
    SELECT animal_id, context_code FROM test_raw WHERE species = 'Goat'
), goat_counts AS (
    SELECT animal_id,
           count(*) AS calls,
           count(*) FILTER (WHERE context_code = 'ShortIsolation') AS iso,
           count(*) FILTER (WHERE context_code = 'FoodFrustration') AS frustr,
           count(*) FILTER (WHERE context_code = 'FoodAnticipation') AS anticip
    FROM goats
    GROUP BY animal_id
)
SELECT animal_id, calls, iso, frustr, anticip
FROM goat_counts
ORDER BY animal_id;

-- 2. Which animals support the caller-reference experiment?
-- Treat anticipation as a reference condition only. Isolation and frustration
-- are evaluation targets. The two cohorts below overlap by design.
-- The last two columns count potential reference donors with repeated observations.
WITH goats AS (
    SELECT animal_id, context_code FROM train_raw WHERE species = 'Goat'
    UNION ALL
    SELECT animal_id, context_code FROM test_raw WHERE species = 'Goat'
), goat_counts AS (
    SELECT animal_id,
           count(*) AS calls,
           count(*) FILTER (WHERE context_code = 'ShortIsolation') AS iso,
           count(*) FILTER (WHERE context_code = 'FoodFrustration') AS frustr,
           count(*) FILTER (WHERE context_code = 'FoodAnticipation') AS anticip
    FROM goats
    GROUP BY animal_id
), eligible AS (
    SELECT * FROM goat_counts
    WHERE iso > 0 AND frustr > 0 AND anticip > 0
), cohorts AS (
    SELECT 'All eligible' AS cohort, * FROM eligible
    UNION ALL
    SELECT 'Without 99030' AS cohort, * FROM eligible WHERE animal_id <> '99030'
)
SELECT cohort, count(*) AS goats, sum(calls) AS total_calls,
       sum(iso) AS isolation, sum(frustr) AS frustration, sum(anticip) AS anticipation,
       sum(iso + frustr) AS target_calls,
       count(*) FILTER (WHERE iso >= 3 AND frustr >= 3 AND anticip >= 3) AS three_each,
       count(*) FILTER (WHERE anticip >= 2) AS two_references,
       count(*) FILTER (WHERE anticip >= 3) AS three_references
FROM cohorts
GROUP BY cohort
ORDER BY cohort;

-- 3. Can the same experiment be repeated in other species?
-- n_matched requires all three specific goat conditions in one animal.
-- three_contexts just counts animals with at least three distinct context codes.
-- Keep the species and ID together. The same numeric ID can occur in different species.
WITH r AS (
    SELECT species, animal_id, context_code, valence, audio_sha256,
           metadata_join_status, sample_rate_hz, call_type FROM train_raw
    UNION ALL
    SELECT species, animal_id, context_code, valence, audio_sha256,
           metadata_join_status, sample_rate_hz, call_type FROM test_raw
    UNION ALL
    SELECT species, animal_id, context_code, valence, audio_sha256,
           metadata_join_status, sample_rate_hz, call_type FROM pig_family_heldout
), ids AS (
    SELECT species, animal_id, count(*) n, count(DISTINCT valence) nv,
           count(DISTINCT context_code) nc,
           count(*) FILTER (WHERE context_code = 'ShortIsolation') iso,
           count(*) FILTER (WHERE context_code = 'FoodFrustration') fr,
           count(*) FILTER (WHERE context_code = 'FoodAnticipation') ant
    FROM r GROUP BY species, animal_id
), sums AS (
    SELECT species, count(*) calls, count(DISTINCT audio_sha256) hashes,
           string_agg(DISTINCT context_code, ', ') contexts,
           string_agg(DISTINCT metadata_join_status, ', ') status,
           string_agg(DISTINCT cast(sample_rate_hz AS VARCHAR), ', ') rates,
           count(DISTINCT call_type) call_type_count
    FROM r GROUP BY species
)
SELECT species, calls, hashes, count(animal_id) n_ids,
       count(*) FILTER (WHERE nv = 2) both_labels,
       count(*) FILTER (WHERE nc >= 3) three_contexts,
       count(*) FILTER (WHERE iso * fr * ant > 0) AS n_matched,
       count(*) FILTER (WHERE iso >= 3 AND fr >= 3 AND ant >= 3) AS n_three_each,
       status, rates, call_type_count, contexts
FROM ids JOIN sums USING (species)
GROUP BY ALL ORDER BY species;

-- 4. Do any supplied hashes repeat across rows, splits, IDs or labels?
-- All counts after n_extra refer to distinct hashes, not row counts.
-- Read across_species first. If positive, inspect the species assignment of
-- the shared hashes before interpreting the per-species counts.
-- The observed snapshot had zero shared hashes between species.
-- An overlap in the derived data does not establish leakage in another paper.
WITH r AS (
    SELECT species, animal_id, context_code, valence, audio_sha256,
           'train' AS subset_name FROM train_raw
    UNION ALL
    SELECT species, animal_id, context_code, valence, audio_sha256,
           'test' AS subset_name FROM test_raw
    UNION ALL
    SELECT species, animal_id, context_code, valence, audio_sha256,
           'other' AS subset_name FROM pig_family_heldout
), h AS (
    SELECT audio_sha256, min(species) AS sp, count(*) AS n,
           count(DISTINCT species) AS nsp, count(DISTINCT animal_id) AS na,
           count(DISTINCT context_code) AS nc, count(DISTINCT valence) AS nv,
           count(DISTINCT subset_name) AS ns
    FROM r GROUP BY audio_sha256
)
SELECT coalesce(sp,'Total') AS taxon, sum(n) AS n_rows, count(*) AS n_hashes,
       sum(n - 1) AS n_extra, count(*) FILTER (WHERE n > 1) AS shared_hashes,
       count(*) FILTER (WHERE ns > 1) AS across_splits,
       count(*) FILTER (WHERE na > 1) AS across_ids,
       count(*) FILTER (WHERE nc > 1) AS across_contexts,
       count(*) FILTER (WHERE nv > 1) AS across_valence,
       count(*) FILTER (WHERE nsp > 1) AS across_species
FROM h GROUP BY ROLLUP(sp) ORDER BY sp;
