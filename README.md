# Evaluation design as the determinant of reported performance in olfactory receptor activity prediction

Deposit accompanying the manuscript by Jin Yoo and Ku Kang.

This holds the data every reported number is computed from and the code that computes them.
It does not hold the raw activity records, which are public in M2OR, nor the full PCM-RF
repository; `pcmrf/` carries only the two files from that repository that the pipeline reads,
so the deposit runs without fetching anything.

## The manuscript sources are not here yet

The manuscript and Supplementary Information sources are held back until the paper is published,
so the directories `ms/` and `si/` are absent from this copy. Eight of the checks read a document
and compare what it says against the record behind it; those report `not run`, with the reason,
and the rest run as usual. They are not disabled and nothing about them is relaxed: adding the two
directories back is all that is needed to run the whole suite, and that is how it is run here
before each release. The sources will be added to this repository when the paper appears.

## Running it

    export DEPOSIT_ROOT=/path/to/this/folder
    export PINNED_PYTHON=/path/to/the/scikit-learn-1.5.2/python
    $PINNED_PYTHON audit/run_all.py --full

The directory layout is the one the code expects; the code resolves every path from
`DEPOSIT_ROOT`, falling back to the folder above the script. `--full` adds the fold guards, a
live reference-registry re-query, and two slow audits. The suite was run from this folder in
this layout before deposit, and reported `everything passes`.

## Two environments, and why

The analysis splits across two Python environments, and using the wrong one fails in a way
that is easy to misread.

- **Fold generation and model refits** require **scikit-learn 1.5.2**. `StratifiedGroupKFold`
  does not return the same partition under other releases, so every reported fold is tied to
  that version. The scripts assert it at start and refuse to run otherwise. This environment
  does not have matplotlib. `PINNED_PYTHON` must point at it.
- **Figures** are drawn with matplotlib in a separate environment. Running the figure scripts
  under the pinned interpreter raises `ModuleNotFoundError`. That is the environment split,
  not a missing dependency.

## Which feature bundle is which

The two bundles carry the same 27,231 pairs and the same 711 by 398 receptor table. They differ
only in the compound block, and the file names rather than the version numbers say which is
which, because in our working tree the numbers ran counter to the contents.

- `rebuild/pcmrf_bundle_v3.npz` is the **main analysis**: the authors' 175-column descriptor
  table, computed with Dragon 7.0. That product is discontinued, so these values can be used but
  not recomputed. With the 65-column receptor block this gives the 240 features of the main arm.
- `rebuild/pcmrf_bundle_v2.npz` is the **sensitivity analysis** of Supplementary Note 3: 164 open
  RDKit descriptors computed here, in place of the block above.

## What is here, and what is not

`per_pair/molor_retrain_scores.npz` holds per-pair scores and null scores for all fifty folds of
the MolOR arm, keyed `<label>_s<seed>_f<fold>_{idx,score,null}`. **The PCM-RF arm has no per-pair
file.** Those scores were not retained. They are not needed to check the reported statistics,
which follow from the per-fold summaries, and they regenerate from the bundle and the fold
generator because that refit is deterministic under the pinned version.

That last claim was checked rather than assumed. `audit/pcmrf_rederived.py --check --limit 1`
regenerates one fold from the bundle and the fold generator and compares it with the stored row.
On ec50_OFF seed 42 fold 0 it returned AUROC 0.8502 against the stored 0.8502, and a marginal
null of 0.7622 against the stored 0.7621732; the null depends only on the partition, so the fold
itself reproduces exactly. One fold takes about seven minutes on two cores, so a full arm is
about six hours.

The per-fold summaries are the layer every reported number comes from: `final/pcmrf_main_by_receptor.csv`
and its siblings, and `audit/pcmrf_*_by_receptor.csv` for the sensitivity arms. Despite the name,
each row is a fold, not a receptor. Table 1 and all six figures are generated from this layer, and
the audits check each document against it.

## Three cautions before running anything

- **`audit/audit29.py`** changes one numeric position of the Supplementary Information at a time and
  restores the file in a `finally` block. If it is interrupted in a way that skips that block, the
  file is left with one digit changed. Check the file's mtime after an interrupted run.
- **`audit/mutate_body.py`** does the same across the manuscript body files and takes about twenty
  minutes. The same caution applies, over more files.
- **`audit/audit30.py --rebuild`** rewrites `audit/body_quantity_map.json` from the current
  manuscript. Rebuilding is how a real regression would be hidden. Run it only after a change you
  intended, and read the diff.

Analysis intermediates carry the key `"_not_a_record"` and are skipped when a scan looks for the
records behind a value. The scan that writes `audit/body_values_without_record.json` once read its
own output as a record, which made the result circular and hid four values a figure's data file did
hold. A list of file names to skip would fail the next time a file is added, so the marker travels
with the file instead. `audit/body_record_scan.py` writes that record, and the suite compares its
count with the ceiling in `audit/body_record_baseline.json`.

Two records name what the audits do not reach. `audit/body_values_without_record.json` lists the
bold body values that no record holds, found by comparing every bold value with every record the
pipeline writes. `audit/audit31.py` covers the body values no other audit reads: four that follow
arithmetically from the cohort, and the four median null scores, which are written to a figure's
data file that the claims-level audits never open. Two values are still outside both, and the
record names them: the count of pairs meeting the inclusion filter, and the count of cohort pairs
that are also the authors' training pairs. Both need a computation over the source tables.

`audit/mutation_baseline.json` records how many single-value changes the Supplementary Information
audit does not notice. The ceiling now stands at zero: every numeric position of the Supplementary
Information is held. It stood at 35 while a value a section wrote more than once could be altered at
one of its places, and three additions closed that. Each ordered list, a Holm vector or a set of
margins or a count out of a total, is matched as a whole and in order. The number of times each
pinned value is written in its own section is recorded in `audit/si_occurrence_baseline.json`, so a
changed back-reference shows up as a shifted count; refresh that record with `audit26.py
--occ-refresh` after an edit that changes how often a value is written, and read the diff before
accepting it. The sizes of the two receptor encodings and the two compound blocks are tied to their
records, `poc60/build_poc27.json` and `poc60/build_poc60.json` for the encodings and the bundles
themselves for the blocks. Raise the ceiling only with a written reason, never to make a failing run
pass. A new kind of check must also be added to what `audit29.py` reads in `verdict()`, or the
measurement will overstate what is held.

## Two files the paper does not report

`audit/pcmrf_exact76_rdkit_by_receptor.csv` and `audit/pcmrf_exact76_rdkit_stats.json` hold a
fourth combination: the open descriptor block of Supplementary Note 3 together with the alignment
correction of Supplementary Note 2. Nothing in the paper cites them, and they are kept here rather
than removed so that the set of refits that were run is visible. Holm correction over the four
cells of that combination gives 1.000, 0.725, 1.000 and 0.725, and no cell reaches the null, so it
agrees with what the paper reports.

`audit/pcmrf_exact76_rdkit_stats.py` writes the statistics file from the table, and it was
checked: regenerating from the stored table reproduces every one of the sixty-eight stored values
with no difference at all. Its comparator is the open-descriptor arm, not the main arm, because
what this combination adds to that arm is the alignment correction alone; merging the main arm
fails the script's own `mtry` assertion rather than producing a wrong number quietly.

No script in this deposit writes the table itself. It regenerates with

    audit/pcmrf_rederived.py --bundle rebuild/pcmrf_bundle_v2.npz \
        --feat audit/pocket65_exact76.npy --out <table.csv>

under the pinned library version, and the first fold of the stored table was checked against a
fresh run and matched to sixteen digits, with the same `mtry` and the same null score. The other
forty-nine folds were not checked. A fold takes about six minutes on two cores, which is more than
a cloud session allows, so the refit belongs on a machine with more of them. Until the table is
matched in full, it is an unverified intermediate: it is not a result of the paper and should not
be read as one. The step from the table to the statistics, by contrast, is verified.

## Generated files

Two kinds of file must not be hand-edited. `ms/table1.tex`, which is not in this copy, is written
by `tab1/maketab1.py` from the statistics file, and a guard in the suite compares it against a fresh
generation and fails on any difference. The six figure PDFs are written by the figure scripts; they are not deposited, since
they regenerate, and the scripts and their input JSON are here.

## Building the documents

`si/si.tex`, once it is here, is a fragment and does not compile on its own; `si/si_submission.tex`
includes it. Compiling the fragment directly produces a long list of errors that look like document
faults and are not.

## Integrity

`MANIFEST.sha256` lists every file with its SHA-256 and size.

## How this deposit was built

It is a build product, not a hand-assembled folder. `make_deposit.py` in the working tree
mirrors the paths the audits and generators read, rewrites the absolute paths in the copied
code so they resolve from `DEPOSIT_ROOT`, adds this README and the per-pair scores, and writes
the manifest. It reports what changed against the previous build, so a file that appears or
disappears is visible rather than silent. Nothing is edited here; edits go to the working tree
and the deposit is rebuilt.
