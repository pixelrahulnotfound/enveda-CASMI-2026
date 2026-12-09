import sys
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

TAUT = rdMolStandardize.TautomerEnumerator()
_K14 = {}


def k14(smi):
    if smi in _K14:
        return _K14[smi]
    if not smi:
        _K14[smi] = None
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        _K14[smi] = None
        return None
    try:
        key = Chem.MolToInchiKey(TAUT.Canonicalize(m))[:14] or None
    except Exception:
        key = None
    _K14[smi] = key
    return key


def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["molecule_id", "smiles"], df.columns
    out = {}
    for mid, s in zip(df.molecule_id, df.smiles):
        out[mid] = [x for x in s.split(";") if x.strip()]
    return df.molecule_id.tolist(), out


def blend_row(a_list, b_list, wa=0.62, wb=0.38):
    # candidate map: k14 -> {"smi": preferred smiles, "ra": rank in A, "rb": rank in B, "order": idx}
    cand = {}
    order = 0
    for i, smi in enumerate(a_list):
        key = k14(smi)
        if key is None:
            continue
        if key not in cand:
            cand[key] = {"smi": smi, "ra": i + 1, "rb": None, "order": order}
            order += 1
        else:
            cand[key]["ra"] = cand[key]["ra"] or (i + 1)
    for j, smi in enumerate(b_list):
        key = k14(smi)
        if key is None:
            continue
        if key not in cand:
            cand[key] = {"smi": smi, "ra": None, "rb": j + 1, "order": order}
            order += 1
        elif cand[key]["rb"] is None:
            cand[key]["rb"] = j + 1

    if not cand:
        return a_list[:25]

    def score(c):
        s = 0.0
        if c["ra"] is not None:
            s += wa / (60 + c["ra"])
        if c["rb"] is not None:
            s += wb / (60 + c["rb"])
        return s

    # pin A's rank-1
    pin_key = None
    for smi in a_list:
        key = k14(smi)
        if key in cand:
            pin_key = key
            break
    pinned = []
    if pin_key is not None:
        pinned = [cand.pop(pin_key)]

    rest = list(cand.values())
    rest.sort(key=lambda c: (-score(c),
                             c["ra"] if c["ra"] is not None else 10**9,
                             c["rb"] if c["rb"] is not None else 10**9,
                             c["order"]))
    out = [c["smi"] for c in pinned] + [c["smi"] for c in rest[: 25 - len(pinned)]]

    # fill short rows from remaining A candidates
    if len(out) < 25:
        seen = {k14(s) for s in out}
        for smi in a_list:
            if len(out) >= 25:
                break
            key = k14(smi)
            if key is None or key in seen:
                continue
            seen.add(key)
            out.append(smi)
    return out[:25]


def main(a_path, b_path, out_path, n_expected=400):
    ids_a, A = load(a_path)
    ids_b, B = load(b_path)
    ids = ids_a
    assert len(ids) == n_expected, f"A rows {len(ids)} != {n_expected}"

    rows = []
    changed = 0
    for mid in ids:
        a_list = A.get(mid, [])
        b_list = B.get(mid, [])
        if not a_list:
            rows.append((mid, ""))
            continue
        out = blend_row(a_list, b_list)
        # dedup by k14 within output, keep order
        seen = set()
        ded = []
        for smi in out:
            key = k14(smi)
            if key is None or key in seen:
                continue
            seen.add(key)
            ded.append(smi)
        if not ded:
            ded = a_list[:25]
        if ded[:1] != a_list[:1]:
            pass
        if ded != a_list:
            changed += 1
        rows.append((mid, ";".join(ded[:25])))

    sub = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    # validation
    assert len(sub) == n_expected
    assert sub.molecule_id.is_unique
    assert sub.smiles.ne("").all()
    counts = sub.smiles.str.count(";") + 1
    assert counts.between(3, 25).all(), (counts.min(), counts.max())
    sub.to_csv(out_path, index=False)
    print(f"wrote {out_path} rows={len(sub)} changed={changed} "
          f"cand_mean={counts.mean():.2f} min={counts.min()} max={counts.max()}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
