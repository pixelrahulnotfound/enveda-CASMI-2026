# Enveda CASMI 2026 — Molecule ID from Mass Spectra

Kaggle Featured Code Competition submission. Given LC-MS/MS spectra for an unknown molecule, the
notebook outputs up to 25 ranked candidate SMILES per `molecule_id` and is scored with molecule-level
**MRR@25** after RDKit tautomer canonicalization and `InChIKey-14` identity matching.

- Competition: <https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra>
- Submission route: Kaggle Code Competition (the notebook runs on Kaggle cloud and writes
  `/kaggle/working/submission.csv`; no CSV upload).
- Final run: GPU (NvidiaTeslaT4), internet disabled, all assets attached as public Kaggle datasets.

## Submission kernel

| Field | Value |
|---|---|
| Kernel slug | `rahulkrttty/casmi26-enveda-final-retrieval-fusion` |
| Local package | `kernel/` |
| Entry file | `kernel/casmi26_enveda_final.ipynb` |
| Metadata | `kernel/kernel-metadata.json` |
| Internet | disabled |
| Accelerator | NvidiaTeslaT4 |
| Kernel version | 1 (completed on GPU, ~55 min) |
| Submission ref | `59477004` (status: PENDING at handoff) |

Output validation (downloaded kernel output):

- `submission.csv`: 400 rows × 2 columns (`molecule_id`, `smiles`).
- All 400 expected IDs present exactly once, in sample-submission order; no extra/missing IDs.
- 3–25 semicolon-separated candidates per row (mean 24.14); no empty values.
- Notebook log reports `SUBMISSION READY ... molecules 400` and the DreaMS reorder scored 398/400 rows.

Push and submit:

```bash
kaggle kernels push -p kernel

kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
  -k rahulkrttty/casmi26-enveda-final-retrieval-fusion \
  -f submission.csv \
  -m "CASMI26 retrieval + neural/physical fusion"
```

## Provenance

The pipeline is a reproduction of a fully public, inspectable high-scoring fork of the
`V66AG` / `0.524 selective-rerank` family, extended with a DreaMS block-cosine reorder. It does not
use private data, leaked labels, or hardcoded visible-test answers. Credit to the original authors:

- José Pedro Solano — V66AG retrieval/analog channel and LightGBM weights.
- omerfarukmerey — `0.524` "rerank only where it helps" selective reranking.
- jnliang — `0.526` STRAT / 6-paradigm H1N1 fusion.
- guiwuer — `0.532` DreaMS union fork used as the base here.
- Public asset datasets listed in `kernel/kernel-metadata.json`.

Every large code cell is stored losslessly (base85 + LZMA) to fit Kaggle's notebook source limit and is
verified against a SHA-256 digest before execution.

## Architecture

```
                        ┌──────────────────────────────────────────────┐
                        │  Competition data: test.parquet spectra      │
                        │  (multi-spectrum molecules, adduct/metadata) │
                        └──────────────────────┬───────────────────────┘
                                               │
              ┌────────────────────────────────┼────────────────────────────────┐
              │                                │                                │
     ┌────────▼─────────┐            ┌─────────▼──────────┐          ┌──────────▼─────────┐
     │ Spectral library │            │ Structure / mass   │          │ Neural spectrum    │
     │ retrieval        │            │ candidate stores   │          │ scorers + DreaMS   │
     │ (modified cosine,│            │ (mass-filtered NP  │          │ (public checkpoints│
     │ entropy, RRF)    │            │ pools, training)   │          │ + embeddings)      │
     └────────┬─────────┘            └─────────┬──────────┘          └──────────┬─────────┘
              │                                │                                │
              └────────────────┬───────────────┴────────────────┬───────────────┘
                               │                                │
                    ┌──────────▼──────────┐          ┌──────────▼──────────┐
                    │ Analog propagation  │          │ Candidate union &   │
                    │ (biotransformation  │          │ InChIKey-14 dedup   │
                    │ edits + LightGBM)   │          │ (no strict intersect│
                    └──────────┬──────────┘          └──────────┬──────────┘
                               │                                │
                               └──────────────┬─────────────────┘
                                              │
                              ┌───────────────▼────────────────┐
                              │ Rank fusion / reranking        │
                              │ • neural reciprocal-rank fusion│
                              │ • selective STRAT reranking    │
                              │ • formula-consensus overlay    │
                              │ • ICE + GLACIER isomer fusion  │
                              │ • DreaMS block-cosine reorder  │
                              └───────────────┬────────────────┘
                                              │
                              ┌───────────────▼────────────────┐
                              │ Molecule aggregation + output  │
                              │ ≤25 valid, distinct SMILES;    │
                              │ semicolon-separated, best-first│
                              │ → /kaggle/working/submission.csv│
                              └────────────────────────────────┘
```

### Stage notes

1. **Retrieval / candidate recall.** Reference-spectrum search and mass/adduct-aware structure pools
   generate candidates. Candidate recall is treated as the upstream ceiling on MRR@25.
2. **Neural evidence.** Public spectrum scorers and DreaMS embeddings contribute rank evidence; all
   weights and adapters are attached offline as public Kaggle dataset assets.
3. **Analog channel.** Mass-shifted spectral neighbours are edited by known biotransformations
   (hydroxylation, methylation, glycosylation, acylation, …) and ranked with a LightGBM ranker trained
   on held-out library molecules.
4. **Selective reranking (STRAT).** Late-stage rerankers are applied only to the `nonweak` stratum;
   the `weak` stratum keeps the pre-overlay list, protecting cases where the answer is already rank 1
   or absent.
5. **Physical isomer fusion.** ICE/GLACIER simulated-spectrum checks reorder isomers under a session
   time guard; guarded and atomically written.
6. **DreaMS block-cosine reorder.** A pretrained DreaMS transformer produces 1024-d embeddings;
   a cosine ranking is fused with the chain order by RRF and may add mass-window candidates. Failures
   fall back to the unchanged submission.
7. **Output validation.** Each row is one `molecule_id`, deduplicated by tautomer-canonicalized
   `InChIKey-14`, with at most 25 semicolon-separated valid SMILES.

## Repository layout

```
kernel/
  casmi26_enveda_final.ipynb   # executable Kaggle notebook (all stages)
  kernel-metadata.json         # sources, GPU, internet-off, code file
README.md
.gitignore                     # excludes local knowledge/prompt files and research snapshots
```

## Validation and reporting policy

- Candidate generation is evaluated by recall before reranking; ranking by MRR@25.
- The notebook's upstream authors report public-LB scores for their variants (the base family is
  documented at 0.524–0.526; the DreaMS fork targets ~0.532). These are **public claims from the
  source notebooks, not reproduced local numbers**.
- No validation metrics are fabricated in this repository. Reproduce on Kaggle cloud with the attached
  competition data and the listed public assets.
- Public leaderboard feedback is secondary to reproducible grouped validation; avoid overfitting the
  public split.

## Constraints respected

- All heavy computation runs on Kaggle cloud (GPU). Nothing multi-gigabyte is processed locally.
- The scoring run has internet disabled and uses only attached competition data + public datasets.
- Credentials are never committed; `knowledge.md` and the agent prompt are local-only via `.gitignore`.
