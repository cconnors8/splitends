"""Per-cell files -> one row per AnnData cell with secreted / membrane calls on the cell's own isotype.

Own isotype comes from a V(D)J column (default `c_call_VDJ_main`). IgG and IgA cells use the pooled IGHG / IGHA
rows (subclass stays as given by the V(D)J column); other isotypes use their own gene row. Junction molecules on
any other gene are reported as mismatches.

Matching cells to BAMs: see `splitends.samples` (obs sample column + cell barcode; optional sample_map).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from . import samples
from .samples import BARCODE_REGEX

VALS = ["igh_umis", "sec_strict", "mem_strict", "conflict_strict", "sec_any", "mem_any", "conflict_any",
        "intron_umis", "raw_umi_only"]


def percell_files(percell_dirs):
    dirs = [percell_dirs] if isinstance(percell_dirs, (str, os.PathLike)) else list(percell_dirs)
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(str(d), "*.igh_percell.tsv.gz")))
    if not files:
        raise FileNotFoundError(f"no *.igh_percell.tsv.gz in {dirs}")
    return files


def read_percell(path, mapq="mapq255", igg_mapq="all"):
    """One per-cell file, reduced to the rows the merge uses: pooled IGHG / IGHA replace their subclass rows;
    IGHG at `igg_mapq`, everything else at `mapq`. Returns (rows, sample name)."""
    pc = pd.read_csv(path, sep="\t", dtype={"sample": str, "barcode": str})
    pooled = {fam for fam in ("IGHG", "IGHA") if (pc.gene == fam).any()}
    sub = pc.gene.str[:4].isin(pooled) & ~pc.gene.isin(pooled)
    want = np.where(pc.gene == "IGHG", igg_mapq, mapq)
    sample = pc["sample"].iat[0] if len(pc) else os.path.basename(path).split(".igh_percell")[0]
    return pc[~sub & (pc.mapq == want)], sample


def _sample_of(path):
    return os.path.basename(path).split(".igh_percell")[0]


def _obs_of(adata_or_obs, cols, fmt="auto"):
    cols = [c for c in dict.fromkeys(cols) if c is not None]
    if isinstance(adata_or_obs, pd.DataFrame):
        obs = adata_or_obs
    elif isinstance(adata_or_obs, (str, os.PathLike)):
        from . import objects

        obs = objects.read_obs(adata_or_obs, fmt)
    else:
        obs = adata_or_obs.obs
    missing = [c for c in cols if c not in obs]
    if missing:
        raise KeyError(f"obs has no column(s) {missing} (obs columns: {', '.join(map(str, obs.columns))})")
    return obs[cols].copy()


def merge_percell(adata_or_obs, percell_dirs, sample_key="sample", sample_map=None, barcode_key=None,
                  barcode_regex=BARCODE_REGEX, vdj_col="c_call_VDJ_main", mapq="mapq255", igg_mapq="all", fmt="auto",
                  verbose=True):
    """Build the per-cell table.

    adata_or_obs: AnnData, its .obs (or any cell metadata DataFrame), or a path (local or s3://) to an .h5ad, or to an
        .rds holding a Seurat or SingleCellExperiment object (needs Rscript); only cell metadata is read.
    fmt: "auto" (from the file ending), "h5ad", "rds", "seurat" or "sce"; see splitends.objects.
    percell_dirs: folder(s) written by `process` (their *.igh_percell.tsv.gz files are used).
    sample_key: obs column naming each cell's library; None for a single-library object.
    sample_map: BAM sample -> obs sample (dict, two-column file or function) where names differ.
    barcode_key / barcode_regex: where the 16-nt cell barcode is (default: found in obs_names).
    Returns (igh, report): igh is indexed like obs with igh_* columns (igh_library = the BAM sample each cell was
    matched to); report lists every BAM sample and obs sample with their match.
    NaN = sample not processed (or no own-isotype gene); 0 = processed, no molecules.
    """
    obs = _obs_of(adata_or_obs, [vdj_col, sample_key, barcode_key], fmt)
    keys = samples.cell_keys(obs, sample_key, barcode_key, barcode_regex)
    files = percell_files(percell_dirs)
    names = [_sample_of(f) for f in files]
    if sample_key is None:
        if len(files) != 1:
            raise ValueError(f"sample_key=None needs exactly one processed sample; found {len(files)}: {names}")
        match = {names[0]: ""}
    else:
        match = samples.resolve(names, keys.library.unique(), sample_map)
    hit = pd.Series(match).dropna()
    dup = hit[hit.duplicated(keep=False)]
    if len(dup):
        raise ValueError(f"several BAM samples match the same obs sample:\n{dup.to_string()}")
    lookup = pd.Series(keys.dropna().index, index=pd.MultiIndex.from_frame(keys.dropna()))
    n_obs = keys.library.value_counts()

    parts, report = [], []
    for f, bam_sample in zip(files, names):
        lib = match[bam_sample]
        row = dict(bam_sample=bam_sample, obs_sample="NA" if lib is None else (lib or "(all cells)"),
                   barcodes_with_igh=0, matched_cells=0, obs_cells=0 if lib is None else int(n_obs.get(lib, 0)))
        if lib is None:
            report.append(row)
            continue
        pc, _ = read_percell(f, mapq, igg_mapq)
        bc = pc.barcode.str.replace(r"-\d+$", "", regex=True)
        pc = pc.assign(cell_id=lookup.reindex(pd.MultiIndex.from_arrays([[lib] * len(pc), bc])).values,
                       igh_library=bam_sample)
        row.update(barcodes_with_igh=int(bc.nunique()), matched_cells=int(pc.cell_id.nunique()))
        report.append(row)
        parts.append(pc[pc.cell_id.notna()].drop(columns=["mapq", "sample", "barcode"]))
    rep = pd.DataFrame(report)
    extra = sorted(set(keys.library.dropna()) - set(hit))
    if sample_key is not None and extra:
        rep = pd.concat([rep, pd.DataFrame(dict(bam_sample="NA", obs_sample=extra, barcodes_with_igh=0,
                                                matched_cells=0, obs_cells=[int(n_obs[e]) for e in extra]))],
                        ignore_index=True)
    lib_of = {v: k for k, v in hit.items()}
    done = {lib_of[s] if s != "(all cells)" else "" for s in rep.obs_sample[rep.matched_cells > 0]}
    if verbose:
        print(rep.to_string(index=False), file=sys.stderr)
        if (rep.bam_sample == "NA").any() or (rep.obs_sample == "NA").any():
            print("unmatched samples above (NA): if the names differ, pass sample_map={bam sample: obs sample}",
                  file=sys.stderr)
        bad = rep[(rep.obs_sample != "NA") & (rep.bam_sample != "NA") & (rep.matched_cells == 0)]
        if len(bad):
            print(f"WARNING samples matched by name but no barcode matched: {', '.join(bad.bam_sample)}; "
                  f"check barcode_key / barcode_regex", file=sys.stderr)
    pc = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["cell_id", "gene", "igh_library"] + VALS)

    genes = set(pc.gene)
    v = obs[vdj_col].astype(str)
    own = v.where(v.isin(genes - {"IGHG", "IGHA"}))
    for fam in ("IGHG", "IGHA"):
        if fam in genes:
            own[v.str.startswith(fam)] = fam
    obs["igh_gene"] = own
    if verbose:
        un = v[own.isna()].value_counts()
        print(f"\n{vdj_col} values without an own-gene row (cells keep NaN calls):\n{un.to_string()}", file=sys.stderr)

    pc = pc.merge(obs[["igh_gene"]], left_on="cell_id", right_index=True)
    is_own = pc.gene == pc.igh_gene
    own_df = pc[is_own].set_index("cell_id")[VALS].add_prefix("igh_").rename(columns={"igh_igh_umis": "igh_umis"})
    mm = pc[~is_own & pc.igh_gene.notna() & ((pc.sec_strict + pc.mem_strict) > 0)]
    mm_sum = mm.groupby("cell_id")[["sec_strict", "mem_strict"]].sum().add_prefix("igh_mismatch_")
    mm_genes = (mm.assign(t=mm.gene + ":" + mm.sec_strict.astype(str) + "/" + mm.mem_strict.astype(str))
                .groupby("cell_id").t.agg(";".join).rename("igh_mismatch_genes"))

    in_run = keys.library.isin(done) & keys.barcode.notna()
    lib_col = keys.library.map(lib_of).where(in_run)
    out = obs[["igh_gene"]].assign(igh_library=lib_col).join(own_df).join(mm_sum).join(mm_genes)
    num = [c for c in out.columns if c not in ("igh_gene", "igh_library", "igh_mismatch_genes")]
    out[num] = out[num].astype(float)
    called = in_run & out.igh_gene.notna()
    out.loc[called, num] = out.loc[called, num].fillna(0)
    out["igh_mismatch_genes"] = out["igh_mismatch_genes"].astype(object)
    out.loc[in_run, "igh_mismatch_genes"] = out.loc[in_run, "igh_mismatch_genes"].fillna("")
    for lvl in ("strict", "any"):
        s, m = out[f"igh_sec_{lvl}"], out[f"igh_mem_{lvl}"]
        out[f"igh_mem_frac_{lvl}"] = m / (s + m).where(s + m > 0)
        out[f"igh_sec_frac_{lvl}"] = 1 - out[f"igh_mem_frac_{lvl}"]
    out["igh_informative"] = (out.igh_sec_strict + out.igh_mem_strict).fillna(0) > 0
    if verbose:
        print(f"\n{len(out)} cells; {in_run.sum()} in processed samples; {called.sum()} with own-gene call; "
              f"{out.igh_informative.sum()} with >=1 strict junction UMI", file=sys.stderr)
    return out, rep


def attach(adata, igh):
    """Add (or replace) the igh_* columns of `igh` in adata.obs. Returns adata."""
    adata.obs = adata.obs.drop(columns=igh.columns, errors="ignore").join(igh)
    adata.obs["igh_informative"] = adata.obs["igh_informative"].fillna(False).astype(bool)
    return adata


def read_igh(path):
    """Read an igh_obs.tsv.gz written by `merge` / `splitends merge`."""
    igh = pd.read_csv(path, sep="\t", dtype={"igh_gene": str, "igh_library": str, "igh_mismatch_genes": str})
    igh = igh.set_index(igh.columns[0])
    igh.index = igh.index.astype(str)
    igh.index.name = None
    if "igh_informative" in igh:
        igh["igh_informative"] = igh["igh_informative"].astype(str).str.lower().eq("true")
    return igh


def merge(obj, percell_dirs, outdir=None, out=None, fmt="auto", sample_key="sample", sample_map=None,
          barcode_key=None, barcode_regex=BARCODE_REGEX, vdj_col="c_call_VDJ_main", mapq="mapq255", igg_mapq="all",
          verbose=True):
    """merge_percell + optional writes. Returns (igh, report).

    obj: AnnData, a cell metadata DataFrame, or a path to an .h5ad or .rds (Seurat or SingleCellExperiment).
    outdir: writes outdir/igh_obs.tsv.gz and outdir/igh_match_report.tsv.
    out: writes a copy of the object with the igh_* columns added, in the input's format (an in-memory AnnData is
         written as .h5ad). For more columns later (e.g. ambient.correct), use splitends.objects.write.
    An in-memory AnnData also gets the columns in its obs.
    """
    igh, rep = merge_percell(obj, percell_dirs, sample_key=sample_key, sample_map=sample_map, barcode_key=barcode_key,
                             barcode_regex=barcode_regex, vdj_col=vdj_col, mapq=mapq, igg_mapq=igg_mapq, fmt=fmt,
                             verbose=verbose)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        igh.to_csv(os.path.join(outdir, "igh_obs.tsv.gz"), sep="\t")
        rep.to_csv(os.path.join(outdir, "igh_match_report.tsv"), sep="\t", index=False)
    in_memory = hasattr(obj, "obs") and not isinstance(obj, pd.DataFrame)
    if in_memory:
        attach(obj, igh)
    if out:
        if isinstance(obj, pd.DataFrame):
            raise ValueError("out= needs an object or a file, not a DataFrame")
        if in_memory:
            obj.write_h5ad(out)
        else:
            from . import objects

            objects.write(obj, igh, out, fmt)
        if verbose:
            print(f"wrote {out}", file=sys.stderr)
    return igh, rep
