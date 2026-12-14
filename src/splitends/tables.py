"""Summary tables of secreted / membrane fractions."""
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes of n (arrays OK). NaN where n == 0."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        d = 1 + z ** 2 / n
        c = (p + z ** 2 / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    lo, hi = np.where(n > 0, c - h, np.nan), np.where(n > 0, c + h, np.nan)
    return lo, hi


def _obs(x):
    return x if isinstance(x, pd.DataFrame) else x.obs


def with_ambient(o):
    """Cells that have an ambient estimate (after splitends.ambient.correct); raises if correct() was not run."""
    if "igh_amb_sec" not in o:
        raise ValueError("ambient=True needs igh_amb_sec / igh_amb_mem: run splitends.ambient.estimate + correct first")
    return o[o.igh_amb_sec.notna()]


def fraction_table(adata_or_obs, by, groups=("IGHM", "IGHA", "IGHG"), group_key="igh_gene", level="strict",
                   sec_col=None, mem_col=None, ambient=False, min_reads_per_cell=3, mask=None):
    """Pooled membrane fraction per `by` x group, with 95% Wilson intervals and per-cell median / mean.

    by: obs column(s) to group by, e.g. "cell_type" or ["cell_type", "day"].
    groups / group_key: which isotypes and the column holding them (igh_gene, or c_call_VDJ_main for subclasses).
    level: "strict" or "any". sec_col / mem_col override the count columns.
    ambient: correct for ambient RNA (splitends.ambient.correct first): pooled sums minus summed expected ambient
             (columns sec_raw / mem_raw / mem_frac_raw keep the uncorrected values), per-cell values from the *_ac
             columns. Strict level; cells of libraries without an estimate are left out.
    min_reads_per_cell: cells with at least this many junction molecules enter the per-cell median / mean.
    mask: optional boolean Series/array on obs to restrict cells.
    Molecule-pooled fractions weight cells by how much IGH they carry (one ASC ~ 100 B cells); the per-cell
    median is the "typical cell" view. Intervals treat molecules as independent, so they are too narrow; descriptive only.
    """
    o = _obs(adata_or_obs)
    if mask is not None:
        o = o[np.asarray(mask, bool)]
    if ambient:
        o = with_ambient(o)
    sec_col, mem_col = sec_col or f"igh_sec_{level}", mem_col or f"igh_mem_{level}"
    by = [by] if isinstance(by, str) else list(by)
    o = o[o[group_key].isin(groups) & o[sec_col].notna()].copy()
    o["_n"] = o[sec_col] + o[mem_col]
    if ambient:
        n_ac = o.igh_sec_strict_ac + o.igh_mem_strict_ac
        o["_f"] = o.igh_mem_strict_ac / n_ac.where(n_ac > 0)
    else:
        o["_f"] = o[mem_col] / o["_n"].where(o["_n"] > 0)
    keys = by + [group_key]
    agg = dict(cells=("_n", "size"), informative=("_n", lambda x: int((x > 0).sum())), sec=(sec_col, "sum"),
               mem=(mem_col, "sum"))
    if ambient:
        agg.update(amb_sec=("igh_amb_sec", "sum"), amb_mem=("igh_amb_mem", "sum"))
    t = o.groupby(keys, observed=True).agg(**agg)
    if ambient:
        t["sec_raw"], t["mem_raw"] = t.sec, t.mem
        t["sec"], t["mem"] = (t.sec - t.amb_sec).clip(lower=0), (t.mem - t.amb_mem).clip(lower=0)
        t["mem_frac_raw"] = t.mem_raw / (t.sec_raw + t.mem_raw).where(t.sec_raw + t.mem_raw > 0)
    t["mem_frac"] = t.mem / (t.sec + t.mem).where(t.sec + t.mem > 0)
    t["lo"], t["hi"] = wilson(t.mem.round(), (t.sec + t.mem).round())
    t["sec_frac"] = 1 - t.mem_frac
    med = o[o._n >= min_reads_per_cell].groupby(keys, observed=True)._f.agg(
        **{f"cells_{min_reads_per_cell}plus": "size", "median_per_cell": "median", "mean_per_cell": "mean"})
    return t.join(med)


def cluster_fraction(adata_or_obs, cluster_key="leiden", group_key="igh_gene", level="strict", fraction="mem",
                     sec_col=None, mem_col=None, ambient=False):
    """Per-cell value = pooled fraction of the cell's (cluster, group); NaN for cells without a group."""
    o = _obs(adata_or_obs)
    full = o
    if ambient:
        o = with_ambient(o)
    sec_col, mem_col = sec_col or f"igh_sec_{level}", mem_col or f"igh_mem_{level}"
    cols = [sec_col, mem_col] + (["igh_amb_sec", "igh_amb_mem"] if ambient else [])
    s = o.groupby([cluster_key, group_key], observed=True)[cols].sum()
    sec, mem = s[sec_col], s[mem_col]
    if ambient:
        sec, mem = (sec - s.igh_amb_sec).clip(lower=0), (mem - s.igh_amb_mem).clip(lower=0)
    f = mem / (sec + mem).where(sec + mem > 0)
    if fraction == "sec":
        f = 1 - f
    idx = pd.MultiIndex.from_arrays([full[cluster_key], full[group_key]])
    return pd.Series(f.reindex(idx).values, index=full.index, dtype=float)
