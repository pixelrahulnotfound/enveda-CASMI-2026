"""Candidate-specific mirror-spectrum cosines for the CASMI26 consensus."""

from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


BIN_DA = 0.01
PRECURSOR_PPM = 20.0
PEAK_COLUMNS = ["ms2_mzs", "ms2_normalized_intensities"]


def mirror_spectrum(precursor, fragments, intensities):
    """Return sorted unique mirror bins and their unit-L2 intensity vector."""
    if precursor is None or not np.isfinite(precursor) or precursor <= 0:
        return None
    if fragments is None or intensities is None or len(fragments) != len(intensities):
        return None
    mass = 2.0 * precursor - np.asarray(fragments, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    keep = np.isfinite(mass) & np.isfinite(intensity) & (mass > 0) & (intensity > 0)
    if not keep.any():
        return None
    bins = np.floor(mass[keep] / BIN_DA).astype(np.int64)
    unique, inverse = np.unique(bins, return_inverse=True)
    sums = np.bincount(inverse, weights=intensity[keep])
    return unique, sums / np.sqrt(np.sum(sums * sums))


def mirror_cosine(query, reference):
    """Cosine between two pre-binned, unit-L2 mirror spectra."""
    _, a, b = np.intersect1d(query[0], reference[0], assume_unique=True, return_indices=True)
    return min(1.0, float(np.sum(query[1][a] * reference[1][b])))


def _query_spectra(path, active_mids):
    by_mid = defaultdict(list)
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=["molecule_id", "precursor_mz", *PEAK_COLUMNS],
                                 batch_size=8192, use_threads=False):
        mids = batch.column("molecule_id")
        batch = batch.filter(pc.is_in(mids, value_set=pa.array(active_mids, type=mids.type)))
        for row in batch.to_pylist():
            precursor = row["precursor_mz"]
            vector = mirror_spectrum(precursor, row[PEAK_COLUMNS[0]], row[PEAK_COLUMNS[1]])
            if vector is not None:
                tol = precursor * PRECURSOR_PPM * 1e-6
                by_mid[str(row["molecule_id"])].append((precursor, tol, vector))
    return by_mid


def _eligible(light, by_key, by_smiles, keys, smiles, queries):
    """Filter identities in Arrow, then match the query-specific precursor window."""
    mask = pc.or_(pc.is_in(light["inchikey14"], value_set=keys),
                  pc.is_in(light["normalized_smiles"], value_set=smiles))
    indices = pc.indices_nonzero(mask)
    hits = light.take(indices).to_pydict()
    result = {}
    for i, key, smi, mass in zip(indices.to_pylist(), hits["inchikey14"],
                                 hits["normalized_smiles"], hits["precursor_mz"]):
        if mass is None or not np.isfinite(mass) or mass <= 0:
            continue
        candidates = set(by_key.get(key, ()))
        candidates.update(by_smiles.get(smi, ()))
        pairs = [(k, vector) for k in candidates for prec, tol, vector in queries[k]
                 if abs(mass - prec) <= tol]
        if pairs:
            result[i] = (mass, pairs)
    return result


def _score_group(source, group, eligible, best, pairs):
    """Decode reference peaks in bounded batches. Convert only eligible rows to Python."""
    rows = np.fromiter(eligible, dtype=np.int64)  # Arrow indices_nonzero is ascending.
    start = cursor = 0
    for chunk in source.iter_batches(row_groups=[group], columns=PEAK_COLUMNS,
                                     batch_size=8192, use_threads=False):
        end = start + len(chunk)
        next_cursor = int(np.searchsorted(rows, end))
        selected = rows[cursor:next_cursor]
        if len(selected):
            peaks = chunk.take(pa.array(selected - start)).to_pydict()
            for i, mz, it in zip(selected, peaks[PEAK_COLUMNS[0]], peaks[PEAK_COLUMNS[1]]):
                precursor, comparisons = eligible[i]
                ref = mirror_spectrum(precursor, mz, it)
                if ref is None:
                    continue
                for k, query in comparisons:
                    score = mirror_cosine(query, ref)
                    pairs[k] += 1
                    if score > best[k]:
                        best[k] = score
        if next_cursor == len(rows):
            break
        start, cursor = end, next_cursor


def compute_loss_scores(evidence_df, query_path, train_path):
    """Maximum eligible cosine per existing candidate; absent/zero scores cast no RRF vote.

    The frozen pipeline exports a tautomer-canonical metric_key. Match training
    inchikey14, with exact normalized SMILES as an additional identity match.
    Multiple query acquisitions and multiple library references are independent
    comparisons; each uses its own precursor. All Arrow reads are single-threaded.
    """
    out = evidence_df[["molecule_id", "smiles"]].copy()
    n = len(out)
    best = np.full(n, -np.inf)
    pairs = np.zeros(n, dtype=np.int64)
    by_key, by_smiles = defaultdict(list), defaultdict(list)
    queries = {}
    active = evidence_df["processed"].fillna(False).to_numpy(dtype=bool)
    if active.any():
        mids = evidence_df["molecule_id"].astype(str).to_numpy()
        by_mid = _query_spectra(query_path, sorted(set(mids[active])))
        for k in np.flatnonzero(active):
            q = by_mid.get(mids[k])
            if not q:
                continue
            queries[k] = q
            row = evidence_df.iloc[k]
            if isinstance(row.metric_key, str) and row.metric_key:
                by_key[row.metric_key].append(k)
            if isinstance(row.smiles, str) and row.smiles:
                by_smiles[row.smiles].append(k)
    if by_key or by_smiles:
        source = pq.ParquetFile(train_path)
        keys = pa.array(list(by_key), type=pa.string())
        smis = pa.array(list(by_smiles), type=pa.string())
        for group in range(source.num_row_groups):
            light = source.read_row_group(group, columns=["inchikey14", "normalized_smiles", "precursor_mz"],
                                          use_threads=False)
            eligible = _eligible(light, by_key, by_smiles, keys, smis, queries)
            if eligible:
                _score_group(source, group, eligible, best, pairs)
    best[pairs == 0] = np.nan
    out["loss_pairs"] = pairs
    out["loss_cosine"] = best
    positive = out["loss_cosine"].where(out["loss_cosine"] > 0)
    out["loss_rank"] = positive.groupby(out["molecule_id"], sort=False).rank(
        ascending=False, method="min").fillna(0).astype(np.int64)
    return out
