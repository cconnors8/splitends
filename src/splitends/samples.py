"""Matching Cell Ranger samples (BAMs) to AnnData cells.

A cell is identified by (library, barcode):
  library  the obs column `sample_key` (default "sample"), whose values are matched to BAM sample names
  barcode  the 16-nt cell barcode, read from the obs column `barcode_key` if given, else found in obs_names with
           `barcode_regex` (one capture group). This works for the usual layouts, e.g. AAAC...-1, AAAC...-1-3
           (scanpy concat), sampleA_AAAC..., sampleA:AAAC...x
BAM sample name -> obs sample value: `sample_map` first if given, then an exact match, then a match ignoring case
and the separators - _ . and spaces. `sample_map` is a dict {bam sample: obs sample}, a two-column TSV/CSV of the
same, or a function bam sample -> obs sample. Names it does not cover pass through unchanged.
"""
import os
import re

import pandas as pd

BARCODE_REGEX = r"([ACGT]{16})"


def _norm(s):
    return re.sub(r"[-_.\s]+", "_", str(s)).strip("_").lower()


def load_map(sample_map):
    """dict / path to a two-column table / callable / None -> function."""
    if sample_map is None:
        return str
    if callable(sample_map):
        return lambda s: str(sample_map(s))
    if isinstance(sample_map, (str, os.PathLike)):
        t = pd.read_csv(sample_map, sep=None, engine="python", header=None, dtype=str, usecols=[0, 1])
        sample_map = dict(zip(t[0].str.strip(), t[1].str.strip()))
    d = {str(k): str(v) for k, v in dict(sample_map).items()}
    return lambda s: d.get(s, s)


def resolve(bam_samples, targets, sample_map=None):
    """{bam sample: target value or None}. Targets are obs sample values (or any names to match against)."""
    f = load_map(sample_map)
    targets = sorted({str(t) for t in targets})
    norm = {}
    for t in targets:
        norm.setdefault(_norm(t), []).append(t)
    out = {}
    for s in bam_samples:
        m = f(s)
        if m in targets:
            out[s] = m
        else:
            c = norm.get(_norm(m), [])
            out[s] = c[0] if len(c) == 1 else None
    return out


def cell_keys(obs, sample_key="sample", barcode_key=None, barcode_regex=BARCODE_REGEX):
    """DataFrame (library, barcode) indexed like obs. library is '' when sample_key is None."""
    if sample_key is not None and sample_key not in obs:
        raise KeyError(f"obs has no column {sample_key!r}; pass sample_key=<obs column with the library/sample name> "
                       f"(obs columns: {', '.join(map(str, obs.columns))})")
    if barcode_key is not None and barcode_key not in obs:
        raise KeyError(f"obs has no column {barcode_key!r}")
    lib = obs[sample_key].astype(str) if sample_key is not None else pd.Series("", index=obs.index)
    src = obs[barcode_key].astype(str) if barcode_key is not None else pd.Series(obs.index.astype(str), index=obs.index)
    bc = src.str.extract(barcode_regex, expand=False)
    if isinstance(bc, pd.DataFrame):
        raise ValueError("barcode_regex must have exactly one capture group")
    if bc.isna().all():
        raise ValueError(f"no cell barcode found with {barcode_regex!r} in "
                         f"{'obs[' + repr(barcode_key) + ']' if barcode_key else 'obs_names'} "
                         f"(e.g. {src.iloc[0]!r}); pass barcode_key= or barcode_regex=")
    k = pd.DataFrame({"library": lib, "barcode": bc}, index=obs.index)
    dup = k.dropna().duplicated(keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} cells share a (library, barcode) pair, e.g. "
                         f"{k[dup].head(4).to_dict('records')}; check sample_key")
    return k
