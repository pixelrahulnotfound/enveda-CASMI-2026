# CASMI 2026 — Handoff for the Next AI (goal: win / reach 0.545)

Competition: `enveda-CASMI26-molecule-id-mass-spectra` (Kaggle code competition).
Task: predict the correct molecule (as SMILES) for each MS/MS spectrum, ranked top-25.
Metric: think MRR@25-style over the 25 SMILES per `molecule_id`. Only **your best submission counts**.

Current best completed submission: **0.531** (`ref 59539872`, six-model fusion + neural rank-1).
Target: **0.545** (above the public single-kernel ceiling of ~0.536 — see "Reality check").

---

## 0. TL;DR for the next agent

1. This is a **code competition**. You submit a **kernel**, not a CSV. Kaggle re-runs your
   notebook on the **hidden test** at scoring time. The output you see locally/commit is NOT what scores.
2. **The hidden test differs from the visible `test.parquet`.** A static/offline blend is rejected with
   "generated a submission file with incorrect format … wrong number of rows or columns". Learned the hard way.
   Therefore: **only a kernel that recomputes predictions from the attached data can score.**
3. Public single-kernel ceiling is ~0.536. To beat it you must build a **real in-kernel ensemble**
   (run/merge multiple models *inside one scoring run*), which is expensive and fragile. See §7 for the
   concrete recipe I recommend.
4. Do **not** submit hand-built CSVs, precomputed blends, or anything keyed on the visible molecule ids.

---

## 1. Hard facts about the data and scoring

- Files (competition dataset): `test.parquet` (~4.8 MB, visible 400 molecules),
  `train.parquet` (~3.0 GB, the reference spectral library), `sample_submission.csv` (43 KB, 400 rows).
- `test.parquet` columns: `molecule_id, spectrum_id, ms2_mzs, ms2_normalized_intensities,
  base_peak_intensity, adduct, ionization_mode, instrument_type, precursor_mz, collision_energy_*`.
- `train.parquet` has, among others: `ingest_lib, inchikey14, normalized_smiles, adduct, precursor_mz,
  ms2_mzs, ms2_normalized_intensities`. `ingest_lib` values seen: `enveda-180`, `enveda-np-examples`.
- Submission format: exactly 2 columns `molecule_id,smiles`; one row per test `molecule_id`;
  `smiles` is up to 25 valid SMILES joined by `;`, best-first. Order of rows must match the sample.
- **Smoke vs rerun:** a saved kernel normally runs only 12 molecules ("smoke") and fills the rest with a
  placeholder like `CCO`. Kaggle scoring sets `KAGGLE_IS_COMPETITION_RERUN` and runs the full test.
  - To validate a *full* run yourself on the visible data, inject at the very top of the config cell:
    `import os; os.environ['KAGGLE_IS_COMPETITION_RERUN']='1'`. (Only for validation; scoring sets it anyway.)
- Visible `sample_submission.csv` molecule_ids are identical to `test.parquet` (400, same order).
  This fooled us into offline blending — but the **hidden** sample/rows differ, so static CSVs are invalid.

## 2. Why the offline blend failed (do not repeat)

We built full visible predictions from two kernels (A: `casmi26-nlr535-full`, B: `casmi26-sixmodel-full`),
merged them with `blend.py` (InChIKey-14 dedup, rank-1 pin, 0.62/0.38 weights), embedded the CSV into a
trivial kernel (`casmi26-blend-535-531`), and submitted.

Result: `ref 59581263` → `COMPLETE` but **no score**, `_error_description`:
> "Your notebook generated a submission file with incorrect format. Some examples causing this are:
> wrong number of rows or columns, empty values, an incorrect data type for a value, or invalid
> submission values from what is expected."

Interpretation: the hidden test's `molecule_id` set/row count ≠ our embedded visible 400. Confirmed that
**any static submission is impossible**; the kernel must derive ids from the hidden test at scoring.
(Reference submission byte sizes: scored ~550–566 KB; our visible blend was 404 KB — different row count.)

## 3. Current leaderboard state (our account: `rahulkrttty`)

| ref | kernel | status | public |
|-----|--------|--------|--------|
| 59588012 | `casmi26-six-model-neutral-loss` (six-model + neutral-loss graft) | PENDING | — |
| 59581268 | `casmi26-nlr535-full` (neutral-loss RRF, "A") | PENDING | — |
| 59539872 | six-model fusion + neural rank-1 | COMPLETE | **0.531** |
| 59528815 | six-model + DreaMS cosine | COMPLETE | 0.473 |
| 59477004 | retrieval + neural/physical fusion | COMPLETE | 0.458 |

- "A" (`casmi26-nlr535-full`) is a forced-full build of the swx neutral-loss RRF kernel; its public claim is
  ~0.535 (unverified here, still PENDING).
- Only the max over submissions matters, so experimental submissions cannot lower your best.

## 4. Kernel inventory (all built, pushed; see repo)

- `kernel_535/` — swx "neutral-loss RRF" pipeline (base family ~0.509–0.535 claim). Uses `neutral_loss.py`
  plus a `consensus.py` layer. Base pipeline is a frozen public notebook (stored compressed in the ipynb).
- `kernel_mizero/` — "six-model fusion + neural rank-1 swap" (our fork; scored **0.531**). Upstream V66AG
  six-model stack; code cells are lzma+b85 compressed in the ipynb and exec'd.
- `kernel_mizero_dreams/` — six-model + DreaMS block-cosine reorder (0.473).
- `kernel_nlr_full/` — forced-full A (injects `KAGGLE_IS_COMPETITION_RERUN=1`).
- `kernel_six_full/` — forced-full B (mizero).
- `kernel_blend/` — the static blend kernel (FAILED — kept as a cautionary artifact; do not resubmit).
- `kernel_mizero_nl/` — **the real ensemble**: mizero's final lists + a neutral-loss mirror-cosine RRF
  reorder appended as the last cell. This is the current best idea (submitted as `59588012`).

Kernel slug gotcha: Kaggle derives the public slug from the **title**, not the metadata `id`. Our id
`rahulkrttty/casmi26-sixmodel-neutralloss` became slug `rahulkrttty/casmi26-six-model-neutral-loss`.
Always use the slug from the push URL for `kernels status` / `competitions submit -k`.

## 5. The neutral-loss graft (already implemented — understand it before extending)

File: `work/graft/graft_apply.py`, module `work/graft/neutral_loss.py` (sha256 `c8e2ec18…`, the exact
pinned swx module). Appended as the final notebook cell of `kernel_mizero_nl`.

What it does, after mizero writes `/kaggle/working/submission.csv`:
1. Reads the final top-25 lists.
2. Builds candidate evidence `(molecule_id, smiles, metric_key, processed=True)` where
   `metric_key = Chem.MolToInchiKey(TautomerEnumerator().Canonicalize(mol))[:14]` — **exactly** the
   pipeline's own K14 canonicalization (this is why train matching works).
3. `compute_loss_scores(features, COMP/test.parquet, COMP/train.parquet)` → per-candidate mirror-cosine
   neutral-loss rank (`loss_rank`) against the 3 GB library, matched by InChIKey-14 (and normalized SMILES).
4. Reorders **ranks 2..n only**, rank-1 pinned, by `score = 0.75/(3+pos) + 0.5/(3+loss_rank)` (loss term only
   if `loss_rank>0`). This is the swx CUSTOM third-vote fusion.
5. Writes atomically (`os.replace`) inside a `try/except` — any failure or zero matches leaves the file
   **byte-identical** to the plain six-model answer. Validated: no-match ⇒ byte-identical.

Observed in the smoke run of `kernel_mizero_nl`: `[graft] neutral-loss votes=15 molecules_reordered(2..n)=4
positions_moved=61`. So matching works on real `train.parquet`; at scoring it processes the full hidden set.

Why it is safe: worst case it is a no-op (= 0.531). It cannot change the candidate set, ids, or rank-1.
Blind risk is limited to partial, wrong reorders; keep `w_loss` modest (0.5) and rank-1 pinned.

## 6. Constraints / environment

- GPU: T4. **Max 2 concurrent GPU batch sessions** per account. Heavy kernels queue; the scoring rerun of
  a submission also consumes a slot, so your own GPU commits can sit QUEUED for 30–90 min.
- Hard limit: 9 h per GPU session. Long pipelines use time guards (`TIME_GUARD_HOURS`, `*_SESSION_S`).
- Internet **disabled**; only attached `dataset_sources` + `kernel_sources` + `competition_sources`.
  Docker image is pinned per kernel (see `kernel-metadata.json`); do not assume packages beyond it.
  `rdkit` is provided via a wheel dataset (e.g. `metric/rdkit-2026-3-3-wheel`).
- CLI: `kaggle` at `/home/pixelnotfound/.local/bin/kaggle` (shebang `/usr/bin/python3`, Python 3.15).
  Auth via `~/.kaggle/credentials.json` (access token). Reinstall into user site if `pandas`/`pyarrow`/
  `rdkit` go missing (`pip install --user ...`).
- Rate limits: Kaggle API returns 429 on rapid output/log downloads. Space requests ~60–90 s, one at a time.
- Submission cap: ~5/day (we used 3; check `kaggle competitions submissions` — it prints "N remaining today").

Useful commands:
```bash
kaggle kernels push -p kernel_mizero_nl
kaggle kernels status  rahulkrttty/<slug>/<version>
kaggle kernels logs    rahulkrttty/<slug>/<version>
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
  -k rahulkrttty/<slug> -f submission.csv -v <version> -m "message"
```
Failure inspection (the CSV/CLI hides the reason; the SDK object exposes it):
```python
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi(); api.authenticate()
for s in api.competition_submissions('enveda-CASMI26-molecule-id-mass-spectra'):
    d=vars(s); print(d['_ref'], d['_status'], d['_public_score'], d['_error_description'])
```

## 7. How to actually win (recommended experiments, in priority order)

### 7a. Genuine in-kernel ensemble (the only path above ~0.536)
You cannot blend two finished submissions. You must run both candidate generators **inside one scoring
run** and merge. Two viable shapes:

- **Cheap / already done (best as of now):** six-model (0.531) + neutral-loss mirror-cosine reorder
  (`kernel_mizero_nl`). Extend the graft with the other swx priors that operate on the mizero candidate
  list without needing the swx base: e.g. a second independent neutral-loss-style spectral match
  (different bin width `BIN_DA`, different `PRECURSOR_PPM`, or DreaMS cosine), fused as extra RRF votes.
  Keep rank-1 pinned; keep each vote weight small; require positive cosine.
- **Expensive / highest ceiling:** run the swx (A, ~0.535) pipeline and the mizero (B, 0.531) pipeline
  sequentially in ONE notebook on the hidden data, write `subA.csv` and `subB.csv` to separate dirs, then
  merge with `blend.py`. Difficulty: both pipelines hardcode `/kaggle/working` and share process globals.
  Strategy: execute each as a **subprocess** (`jupyter nbconvert`/`exec` in a child with a different CWD)
  or extract their `runner.py` and pass different `ROOT`s; ensure fresh dirs. High runtime risk vs the 9 h
  limit — keep the second pipeline fast or skip its optional stages.

### 7b. Improve the six-model base itself
The six-model core scored 0.531; the neural rank-1 swap and priors are already layered. Look for
under-used signals in `train.parquet` (e.g. richer `ingest_lib` filtering, adduct-aware neutral mass,
timsTOF mass accuracy) and add them as *rank-2..n* reorders (never touch rank-1 without the library shield).

### 7c. Validation without the hidden set
You can't see hidden. Validate choices on the visible 400 with **forced-full** kernels
(`KAGGLE_IS_COMPETITION_RERUN=1`) and compare *local* MRR only if you can score locally — you generally
can't (no labels). So prefer changes that are **provably rank-1-safe and monotone** (only add RRF votes for
candidates with positive spectral evidence; pin rank-1; atomic no-op fallback).

### 7d. What NOT to do
- Static/blended CSVs, precomputed ids, anything keyed on visible molecules → format-fail.
- Touching rank-1 without a strong library/consensus shield (documented drops e.g. 0.500 → 0.459).
- Same candidate multiset reordered with a weak signal and large weight — can regress mid-ranks.
- Relying on "public 0.536+" single kernels: public ceiling is ~0.536; gains must come from real ensembling.

### 7e. Reality check
0.545 is likely **private-ensemble territory** (more/better models or data than public kernels). If you
can't run a true ensemble within the 9 h GPU limit, the realistic ceiling with these public assets is
~0.535. Set expectations: the safe, guaranteed result from this repo is **0.531–0.535**; the graft is the
one live shot at ~0.535–0.54.

## 8. Repo map

```
blend.py                     # validated A+B merge (InChIKey-14 dedup, rank-1 pin) — for reference only
work/graft/neutral_loss.py   # exact pinned swx neutral-loss module
work/graft/graft_apply.py    # neutral-loss RRF reorder (atomic, no-op fallback) — the ensemble logic
kernel_535/                  # swx neutral-loss RRF pipeline
kernel_mizero/               # six-model fusion + neural rank-1 (0.531)
kernel_mizero_dreams/        # six-model + DreaMS (0.473)
kernel_mizero_nl/            # six-model + neutral-loss graft  <-- current best idea
kernel_nlr_full/             # forced-full A
kernel_six_full/             # forced-full B
kernel_blend/                # FAILED static blend (do not resubmit)
README.md                    # original architecture notes
```

## 9. Immediate next actions
1. Wait for `59581268` (A, ~0.535 claim) and `59588012` (graft) to finish scoring; record scores.
2. If graft > 0.531: extend it (§7a cheap shape) with a second spectral vote and resubmit (2 slots left).
3. If you attempt the two-pipeline ensemble (§7a expensive): prototype the subprocess/ROOT isolation on a
   smoke commit first; verify both `subA.csv`/`subB.csv` row ids match `COMP/sample_submission.csv`.
4. Keep every submission's code in a kernel (never a static file). Only the best score counts.
