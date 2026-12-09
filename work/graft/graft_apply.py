"""Neutral-loss RRF reorder for the CASMI26 six-model submission.

Pins rank 1 per molecule and reorders ranks 2..n with
    score = w_mid/(K+pos) + (w_loss/(K+loss_rank) if loss_rank>0 else 0)
where pos is the current position (2..n) in the six-model answer list and
loss_rank is the mirror-cosine neutral-loss rank of the candidate.

The candidate set, molecule ordering and <=25 cap are preserved exactly; only
the order of positions 2..n can change. Falls back to the untouched file when
no neutral-loss scores are available (identical to the plain six-model answer).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _inchikey14_factory():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()

    def k14(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None
            try:
                mol = taut.Canonicalize(mol)
            except Exception:
                pass
            key = Chem.MolToInchiKey(mol)
            return key[:14] if key else None
        except Exception:
            return None

    return k14


def apply_graft(root, comp, w_mid=0.75, w_loss=0.5, offset=3.0, code_dir=None):
    root = Path(root)
    comp = Path(comp)
    path = root / "submission.csv"
    for req in (path, comp / "test.parquet", comp / "train.parquet"):
        if not req.exists():
            raise FileNotFoundError(req)

    code_dir = Path(code_dir) if code_dir else root / "_graft"
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from neutral_loss import compute_loss_scores

    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert sub.molecule_id.is_unique, "molecule_id not unique"
    before_ids = sub.molecule_id.tolist()
    lists = {m: [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    for m, smis in lists.items():
        assert 1 <= len(smis) <= 25, (m, len(smis))
        assert len(smis) == len(dict.fromkeys(smis)), ("dupe", m)

    k14 = _inchikey14_factory()
    rows = []
    for mid, smis in lists.items():
        for smi in smis:
            rows.append((mid, smi, k14(smi)))
    feat = pd.DataFrame(rows, columns=["molecule_id", "smiles", "metric_key"])
    feat["processed"] = True

    loss = compute_loss_scores(feat, comp / "test.parquet", comp / "train.parquet")
    lr = {(str(a), b): int(c) for a, b, c in zip(loss.molecule_id, loss.smiles, loss.loss_rank)}

    out_rows = []
    moved_total = 0
    changed_top2plus = 0
    n_votes = 0
    for mid, smis in lists.items():
        first, rest = smis[0], smis[1:]
        scored = []
        for pos, smi in enumerate(rest, start=2):
            base = w_mid / (offset + pos)
            rank = lr.get((str(mid), smi), 0)
            bonus = (w_loss / (offset + rank)) if rank > 0 else 0.0
            if rank > 0:
                n_votes += 1
            scored.append((base + bonus, -pos, smi, pos))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        new_rest = [t[2] for t in scored]
        if new_rest != rest:
            changed_top2plus += 1
            moved_total += sum(1 for a, b in zip(new_rest, rest) if a != b)
        new = [first] + new_rest
        assert len(new) == len(smis) and set(new) == set(smis)
        assert len(new) == len(dict.fromkeys(new)) and len(new) <= 25
        out_rows.append((mid, ";".join(new)))

    result = pd.DataFrame(out_rows, columns=["molecule_id", "smiles"])
    assert result.molecule_id.tolist() == before_ids
    tmp = path.with_suffix(".csv.graft_tmp")
    result.to_csv(tmp, index=False)
    os.replace(tmp, path)
    print(
        f"[graft] neutral-loss votes={n_votes} molecules_reordered(2..n)={changed_top2plus} "
        f"positions_moved={moved_total} w_mid={w_mid} w_loss={w_loss} K={offset}"
    )
    return dict(n_votes=n_votes, reordered=changed_top2plus, moved=moved_total)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--comp", required=True)
    ap.add_argument("--code-dir", default=None)
    a = ap.parse_args()
    apply_graft(a.root, a.comp, code_dir=a.code_dir)
