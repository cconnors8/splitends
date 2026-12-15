"""Ambient RNA correction from Cell Ranger's candidate empty droplets.

Plasma cells express abundant secreted-form IGH mRNA, and cell-free RNA in the suspension can enter any droplet. In a
B cell with few IGH molecules of its own, ambient molecules of the same isotype are indistinguishable from its own.

Candidate empty droplets are defined from Cell Ranger, not from the AnnData:
  empty = barcode NOT called as a cell by Cell Ranger (any sample of the run) with total UMIs (Gene Expression, all
          genes, from raw_feature_bc_matrix.h5) inside `umi_range` (default 10-100).
  This is an operational definition: an uncalled cell with little RNA can fall in that range and add its own IGH.
Ambient per droplet, per library x isotype = strict secreted / membrane junction molecules in those empty droplets
divided by their number (empties with no IGH read count in the denominator). Each cell's expected ambient is then
the value for its library and own isotype.

Assumes cell droplets receive the same ambient as empty droplets. The correction applies to the strict calls.

    process.process(..., barcodes=True)               # or: splitends barcodes --root ... --outdir ...
    amb = ambient.estimate(["splitends_out"])
    ambient.correct(adata, amb)
    tables.fraction_table(adata, by="cell_type", ambient=True)
"""
import os
import re
import sys

import numpy as np
import pandas as pd

from . import _io
from .merge import percell_files, read_percell

_BC = re.compile(r"^[ACGTN]+-\d+$")


# ---------------------------------------------------------------- barcode table (Cell Ranger raw matrix + cell calls)
def raw_totals(h5_path, feature_type="Gene Expression"):
    """Total UMIs per barcode for one feature type, from a 10x raw_feature_bc_matrix.h5."""
    import h5py
    import scipy.sparse as sp

    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        bc = m["barcodes"][:].astype(str)
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
        ft = m["features"]["feature_type"][:].astype(str)
    return pd.Series(np.asarray(X[ft == feature_type].sum(axis=0)).ravel(), index=bc, name="total_umis")


def called_barcodes(paths):
    """Union of barcodes in sample_filtered_barcodes.csv files (any column that looks like ACGT...-1)."""
    out = set()
    for p in paths:
        for line in _io.read_text(p).splitlines():
            out.update(t.strip() for t in line.split(",") if _BC.match(t.strip()))
    return out


def write_barcode_table(x, outdir, tmpdir=None, verbose=True):
    """Write {sample}.barcodes.tsv.gz (barcode, total_umis, cr_cell) for one entry of process.find_bams()."""
    if not x.get("raw_h5") or not x.get("called"):
        print(f"WARNING {x['sample']}: no raw_feature_bc_matrix.h5 or sample_filtered_barcodes.csv in the run folder; "
              "no barcode table (ambient correction unavailable for this sample)", file=sys.stderr)
        return None
    h5 = _io.local_copy(x["raw_h5"], tmpdir) if _io.is_s3(x["raw_h5"]) else x["raw_h5"]
    try:
        tot = raw_totals(h5)
    finally:
        if h5 != x["raw_h5"]:
            os.remove(h5)
    called = called_barcodes(x["called"])
    t = pd.DataFrame({"barcode": tot.index, "total_umis": tot.values.astype(int), "cr_cell": tot.index.isin(called)})
    t = t[t.total_umis > 0]
    path = os.path.join(outdir, f"{x['sample']}.barcodes.tsv.gz")
    t.to_csv(path, sep="\t", index=False)
    if verbose:
        print(f"{x['sample']}: barcode table {len(t)} barcodes, {int(t.cr_cell.sum())} Cell Ranger cells "
              f"(cell calls from {len(x['called'])} file(s))", file=sys.stderr)
    return path


def barcodes(roots, outdir, bam_name="sample_alignments.bam", run_regex=None, keep=None, sample_map=None, tmpdir=None,
             verbose=True):
    """Write barcode tables for runs already processed (reads only the Cell Ranger matrix / cell-call files)."""
    from .process import find_bams

    os.makedirs(outdir, exist_ok=True)
    tmpdir = tmpdir or os.path.join(outdir, "_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    return [write_barcode_table(x, outdir, tmpdir=tmpdir, verbose=verbose)
            for x in find_bams(roots, bam_name=bam_name, run_regex=run_regex, keep=keep, sample_map=sample_map,
                               verbose=verbose)]


# ---------------------------------------------------------------- estimate
def estimate(percell_dirs, umi_range=(10, 100), mapq="mapq255", igg_mapq="all", verbose=True):
    """Ambient strict junction molecules per droplet, per library (BAM sample) x gene, from empty droplets.

    Needs {sample}.barcodes.tsv.gz next to each {sample}.igh_percell.tsv.gz. Genes as in the merge (pooled IGHG /
    IGHA). Returns a table indexed (sample, gene): n_empty, empty_sec, empty_mem, amb_sec, amb_mem, amb_mem_frac.
    """
    lo, hi = umi_range
    rows = []
    for f in percell_files(percell_dirs):
        pc, sample = read_percell(f, mapq, igg_mapq)
        bf = f.replace(".igh_percell.tsv.gz", ".barcodes.tsv.gz")
        if not os.path.exists(bf):
            if verbose:
                print(f"WARNING {sample}: no barcode table ({os.path.basename(bf)}); skipped", file=sys.stderr)
            continue
        b = pd.read_csv(bf, sep="\t", dtype={"barcode": str})
        empty = set(b.barcode[(~b.cr_cell.astype(bool)) & b.total_umis.between(lo, hi)])
        n = len(empty)
        e = pc[pc.barcode.isin(empty)].groupby("gene")[["sec_strict", "mem_strict"]].sum()
        for g in sorted(set(pc.gene)):
            s, m = (e.loc[g, "sec_strict"], e.loc[g, "mem_strict"]) if g in e.index else (0, 0)
            rows.append(dict(sample=sample, gene=g, n_empty=n, empty_sec=int(s), empty_mem=int(m),
                             amb_sec=s / n if n else np.nan, amb_mem=m / n if n else np.nan))
        if verbose and n < 100:
            print(f"WARNING {sample}: only {n} empty droplets in total UMIs {lo}-{hi}", file=sys.stderr)
    out = pd.DataFrame(rows).set_index(["sample", "gene"])
    out["amb_mem_frac"] = out.amb_mem / (out.amb_sec + out.amb_mem).where(out.amb_sec + out.amb_mem > 0)
    return out


def _obs(adata):
    return adata if isinstance(adata, pd.DataFrame) else adata.obs


def _cell_library(adata):
    """BAM sample of each cell, as matched by the merge (obs column igh_library)."""
    if "igh_library" not in _obs(adata):
        raise KeyError("obs has no igh_library column; run splitends.merge first")
    return _obs(adata)["igh_library"].astype(object)


def correct(adata, amb, verbose=True):
    """Add per-cell expected ambient and corrected strict counts to adata.obs (or to the table from merge.merge).

    igh_amb_sec, igh_amb_mem              expected ambient molecules (library x own isotype)
    igh_sec_strict_ac, igh_mem_strict_ac  counts minus ambient, clipped at 0
    igh_mem_frac_strict_ac, igh_sec_frac_strict_ac
    Per-cell clipping inflates single cells slightly; pooled values (ambient=True in tables / plots) subtract the
    summed ambient instead. Cells of libraries without an estimate get NaN ambient and NaN corrected values.
    Cells are assigned to libraries by the merge (obs column igh_library).
    """
    obs = _obs(adata)
    lib = _cell_library(adata)
    key = pd.MultiIndex.from_arrays([lib.values, obs.igh_gene.astype(object).values])
    called = obs.igh_sec_strict.notna().values & obs.igh_gene.notna().values
    for src, dst in (("amb_sec", "igh_amb_sec"), ("amb_mem", "igh_amb_mem")):
        v = amb[src].reindex(key).values
        obs[dst] = np.where(called, v, np.nan)
    if verbose:
        miss = sorted(set(lib[called & obs.igh_amb_sec.isna().values].fillna("unmatched")))
        if miss:
            print(f"ambient.correct: no estimate for {', '.join(miss)}; those cells keep NaN corrected values",
                  file=sys.stderr)
    obs["igh_sec_strict_ac"] = (obs.igh_sec_strict - obs.igh_amb_sec).clip(lower=0)
    obs["igh_mem_strict_ac"] = (obs.igh_mem_strict - obs.igh_amb_mem).clip(lower=0)
    n = obs.igh_sec_strict_ac + obs.igh_mem_strict_ac
    obs["igh_mem_frac_strict_ac"] = obs.igh_mem_strict_ac / n.where(n > 0)
    obs["igh_sec_frac_strict_ac"] = 1 - obs.igh_mem_frac_strict_ac
    return adata


def pooled(df, sec_col="igh_sec_strict", mem_col="igh_mem_strict", ambient=False):
    """Summed (secreted, membrane) for a group of cells; ambient=True subtracts the summed expected ambient
    then clips each total at 0. This avoids per-cell clipping, but the clip can still bias a group with few
    molecules of one form upward."""
    s, m = df[sec_col].sum(), df[mem_col].sum()
    if ambient:
        s, m = max(s - df["igh_amb_sec"].sum(), 0.0), max(m - df["igh_amb_mem"].sum(), 0.0)
    return s, m
