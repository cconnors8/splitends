"""Plots. Every function returns the matplotlib Figure; pass `out="path.png"` (or .pdf) to also save it.

read_scheme      where Read 2 falls on the secreted / membrane transcript models, per sample group
umap_fraction    membrane (or secreted) fraction on an embedding, per cell or pooled per cluster
violin_fraction  per-cell fraction by cluster (or any obs column), with the pooled value marked
trajectory       pooled fraction over time (e.g. day) per subject, with Wilson intervals
coverage_qc      per-sample depth + region counts (written by `process`)
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from .sites import derive_sites
from .tables import cluster_fraction, wilson, with_ambient

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
FORM_COLORS = dict(shared="#9c9c9c", sec="#00b894", mem="#6a4ce2")
COVERAGE_COLOR = "#257de0"
LINE_COLORS = ["#257de0", "#e8762d", "#00a3a3", "#c2399a", "#7a8a00", "#8a5cd6", "#d64545", "#5e5e5e"]
FAMILIES = {"IGHG": ("IGHG1", "IGHG2", "IGHG3", "IGHG4"), "IGHA": ("IGHA1", "IGHA2")}
FAMILY_LABEL = {"IGHG": "IgG (IGHG1-4 pooled)", "IGHA": "IgA (IGHA1-2 pooled)"}
DEFAULT_GROUPS = ("IGHM", "IGHA", "IGHG")


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2)


def _save(fig, out, dpi=200):
    if out:
        root, ext = os.path.splitext(out)
        for e in ([ext] if ext else [".png", ".pdf"]):
            fig.savefig(root + e, dpi=dpi, bbox_inches="tight")
    return fig


def _obs(x):
    return x if isinstance(x, pd.DataFrame) else x.obs


# ======================================================================== read scheme
def _geom(s):
    D, minus = s["donor"], s["minus"]
    rel = (lambda p: D - p) if minus else (lambda p: p - D)
    span = lambda e: tuple(sorted((rel(e[0]), rel(e[1]))))
    sec, mem, last = span(s["sec_only"]), [span(e) for e in s["mem_exons"]], span(s["last_shared_exon"])
    return dict(site=s, span=span, sec=sec, mem=mem, lm=[last[0], 0, sec[1]] + [p for e in mem for p in e])


def _natural(s):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", str(s)) if t]


def _split_label(split):
    """split -> function sample -> label: regex (captured groups joined, or the whole match), dict, or callable."""
    if callable(split):
        return lambda s: str(split(s))
    if isinstance(split, dict):
        return lambda s: str(split.get(s, "NA"))
    rx = re.compile(split)

    def f(s):
        m = rx.search(s)
        if not m:
            return "NA"
        return " ".join(g for g in m.groups() if g) if rx.groups else m.group(0)
    return f


def _sample_groups(samples, groups, split):
    if groups is None:
        base = [("all", ".")]
    elif isinstance(groups, dict):
        base = list(groups.items())
    else:
        base = list(groups)
    label = _split_label(split) if split is not None else None
    out = []
    for name, pat in base:
        members = sorted(s for s in samples if re.search(pat, s))
        if label is None:
            out.append((name, members))
            continue
        sub = {}
        for smp in members:
            sub.setdefault(label(smp), []).append(smp)
        for key in sorted(sub, key=lambda k: (k == "NA", _natural(k))):
            out.append(((name + " " if name != "all" else "") + key, sub[key]))
    return out


def read_scheme(indirs, gtf, gene="IGHM", groups=None, split=None, overlay=False, mapq=None,
                line_colors=None, coverage_color=COVERAGE_COLOR, form_colors=None,
                title=None, width=10, out=None, verbose=True):
    """Transcript models + pooled Read 2 coverage per sample group, with strict junction counts.

    indirs: folder(s) written by `process`. gtf: the GTF that run used.
    gene: IGHM, IGHA1, ..., or IGHG / IGHA for the subclasses pooled (aligned to IGHG1 / IGHA1 at landmarks:
          last shared exon start, divergence point, tailpiece end, membrane exon starts/ends).
    groups: {name: regex on sample name} (or list of pairs); default one group of all samples.
    split: splits each group by a label per sample: a regex on the sample name (captured groups joined, e.g.
           r"_(d\\d+)$" -> "d14"), a dict {sample: label}, or a function sample -> label. Labels sort naturally.
    overlay: one panel, every group as a line scaled to its depth over the 50 nt before the divergence point.
    mapq: "mapq255" or "all" (default: all for IgG, mapq255 otherwise).
    line_colors: list for overlay lines; coverage_color: fill for separate panels;
    form_colors: dict(shared=, sec=, mem=) for the transcript models and shading.
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.patches import Arc
    from matplotlib.transforms import blended_transform_factory

    fc = {**FORM_COLORS, **(form_colors or {})}
    lines = line_colors or LINE_COLORS
    pool = gene in FAMILIES
    mapq = mapq or ("all" if gene.startswith("IGHG") else "mapq255")
    if gene.startswith("IGHG") and mapq == "mapq255" and verbose:
        print("WARNING: IgG junction reads are often multimapped; consider mapq='all'", file=sys.stderr)
    indirs = [indirs] if isinstance(indirs, (str, os.PathLike)) else list(indirs)

    sites = derive_sites(gtf, FAMILIES[gene] if pool else (gene,), verbose=verbose)
    genes = list(sites)
    if not genes:
        raise ValueError(f"{gene}: no secreted/membrane transcript pair in the GTF")
    geo = {g: _geom(sites[g]) for g in genes}
    ref = genes[0]
    R = geo[ref]
    if pool and len({len(geo[g]["lm"]) for g in genes}) > 1:
        raise ValueError("subclasses differ in membrane exon count; cannot pool by landmarks")
    tx = {"secreted": R["site"]["sec_tx_exons"], "membrane": R["site"]["mem_tx_exons"]}
    xr = [min(R["span"](e)[0] for t in tx.values() for e in t), max(R["span"](e)[1] for t in tx.values() for e in t)]
    if pool:
        xr[0] = R["lm"][0]

    files = {}
    for d in indirs:
        for f in glob.glob(os.path.join(d, "*.igh_depth.tsv.gz")):
            files[os.path.basename(f).split(".igh_depth")[0]] = d
    col = f"depth_{mapq}"
    grid = np.arange(xr[0], xr[1] + 1)
    G = []
    for name, members in _sample_groups(files, groups, split):
        if not members:
            continue
        dep, sec_n, mem_n = np.zeros(len(grid)), 0, 0
        for smp in members:
            d = pd.read_csv(os.path.join(files[smp], f"{smp}.igh_depth.tsv.gz"), sep="\t", usecols=["gene", "rel", col])
            for g in genes:
                ser = d[d.gene == g].set_index("rel")[col]
                src = np.rint(np.interp(grid, R["lm"], geo[g]["lm"])).astype(int) if pool else grid
                dep += ser.reindex(src).fillna(0).values
            if pool:
                pc = pd.read_csv(os.path.join(files[smp], f"{smp}.igh_percell.tsv.gz"), sep="\t",
                                 usecols=["gene", "mapq", "sec_strict", "mem_strict"])
                pc = pc[(pc.gene == gene) & (pc.mapq == mapq)]
                sec_n, mem_n = sec_n + int(pc.sec_strict.sum()), mem_n + int(pc.mem_strict.sum())
            else:
                c = pd.read_csv(os.path.join(files[smp], f"{smp}.igh_counts.tsv"), sep="\t")
                c = c[(c.gene == gene) & (c.mapq == mapq)].set_index("class").umis_CB_UB
                sec_n, mem_n = sec_n + int(c.get("cross_donor", 0)), mem_n + int(c.get("donor_M1_splice", 0))
        G.append(dict(name=name, n=len(members), depth=pd.Series(dep, index=grid), sec=sec_n, mem=mem_n))
        if verbose:
            print(f"{name}: {len(members)} libraries: {', '.join(members)}", file=sys.stderr)
    if not G:
        raise ValueError("no samples matched the groups")
    if overlay and len(G) > len(lines) and verbose:
        print(f"WARNING: {len(G)} lines; colors repeat after {len(lines)}", file=sys.stderr)
    frac_txt = lambda g: f"{100 * g['mem'] / (g['mem'] + g['sec']):.1f}%" if g["mem"] + g["sec"] else "n/a"

    n = 1 if overlay else len(G)
    fig, axes = plt.subplots(n + 1, 1, figsize=(width, 1.9 + (3.2 if overlay else 2.3 * n)), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.6] + ([3.2] if overlay else [2.3] * n), hspace=0.25))
    mx, pad = axes[0], 0.02 * (xr[1] - xr[0])
    for y, label in [(1, "secreted"), (0, "membrane")]:
        ex = sorted((max(e0, xr[0]), e1) for e0, e1 in (R["span"](e) for e in tx[label]) if e1 >= xr[0])
        for (a0, a1), (b0, b1) in zip(ex[:-1], ex[1:]):
            if label == "membrane" and a1 >= -1 and a0 <= 0:
                mx.plot([a1, (a1 + b0) / 2, b0], [y, y + 0.32, y], color=fc["mem"], lw=1.4)
            else:
                mx.plot([a1, b0], [y, y], color=INK2, lw=1)
        for e0, e1 in ex:
            parts = [(e0, min(e1, 0), fc["shared"])] if e0 <= 0 else []
            if e1 > 0:
                parts.append((max(e0, 1), e1, fc["sec"] if label == "secreted" else fc["mem"]))
            for p0, p1, c in parts:
                if p1 >= p0:
                    mx.add_patch(plt.Rectangle((p0 - 0.5, y - 0.18), p1 - p0 + 1, 0.36, color=c, lw=0))
        mx.text(xr[0] - pad, y, label, ha="right", va="center", color=INK, fontsize=9)
    mx.set_ylim(-0.5, 1.6)
    mx.axis("off")
    mq_txt = "uniquely mapped" if mapq == "mapq255" else "all primary alignments"
    t = title or f"{FAMILY_LABEL.get(gene, gene)}: where Read 2 falls ({mq_txt})"
    if title is None and pool:
        t += f"\nsubclasses aligned to {ref} at landmarks (last shared exon, divergence point, tailpiece end, membrane exons)"
    elif title is None and gene.startswith("IGHG"):
        t += "\nIgG subclasses share sequence near the junction: reads at this locus include other IgG subclasses"
    mx.set_title(t, loc="left", color=INK, fontsize=11)

    def shade(ax):
        for e, c in [(R["sec"], fc["sec"])] + [(e, fc["mem"]) for e in R["mem"]]:
            ax.axvspan(e[0] - 0.5, e[1] + 0.5, color=c, alpha=0.10, lw=0)

    if overlay:
        ax = axes[1]
        shade(ax)
        for k, g in enumerate(G):
            d = g["depth"]
            r0 = d.loc[-50:-1].mean()
            y = (d / r0).where(d > 0) if r0 > 0 else d * np.nan
            ax.plot(y.index, y.values, color=lines[k % len(lines)], lw=1.4,
                    label=f"{g['name']} ({g['n']} libraries): membrane splice {g['mem']:,} / read-through "
                          f"{g['sec']:,} UMIs = {frac_txt(g)} membrane")
        ax.set_yscale("log")
        _style(ax)
        ax.set_ylabel("coverage relative to\nlast shared exon", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), labelcolor=INK2)
    else:
        for ax, g in zip(axes[1:], G):
            x, y = g["depth"].index.values, g["depth"].values
            shade(ax)
            ax.fill_between(x, y, step="mid", color=coverage_color, alpha=0.85, lw=0)
            ax.set_yscale("symlog", linthresh=1)
            top = max(10, y.max())
            ax.set_ylim(0, top * 400)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, t=top: f"{v:g}" if v <= t else ""))
            _style(ax)
            ax.set_ylabel("R2 depth (reads)", color=INK2, fontsize=9)
            m1 = R["mem"][0][0]
            tr = blended_transform_factory(ax.transData, ax.transAxes)
            ax.add_patch(Arc((m1 / 2, 0.68), m1, 0.4, theta1=0, theta2=180, transform=tr, color=fc["mem"], lw=1.8))
            ax.text(m1 / 2, 0.9, f"membrane splice: {g['mem']:,} UMIs", transform=tr, ha="center", va="bottom",
                    color=INK, fontsize=9)
            ax.text(0.01, 0.80, f"secreted read-through: {g['sec']:,} UMIs", transform=ax.transAxes, ha="left",
                    va="center", color=INK, fontsize=9, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
            ax.set_title(f"{g['name']}  ({g['n']} libraries)  ·  membrane fraction {frac_txt(g)}", loc="left",
                         color=INK, fontsize=10)
    for ax in axes:
        ax.axvline(0, color=INK, ls="--", lw=0.9)
    xl = "nt from divergence point, transcript direction (<0 shared constant exons, >0 form-specific)"
    axes[-1].set_xlabel(xl + (f"; {ref} coordinates" if pool else ""), color=INK2, fontsize=9)
    axes[-1].set_xlim(xr[0] - pad, xr[1] + pad)
    return _save(fig, out)


# ======================================================================== embeddings
def _light(adata, basis, obs):
    import anndata as ad

    return ad.AnnData(obs=obs, obsm={f"X_{basis}": np.asarray(adata.obsm[f"X_{basis}"])[adata.obs_names.get_indexer(obs.index)]})


def umap_fraction(adata, groups=DEFAULT_GROUPS, group_key="igh_gene", mode="cell", fraction="mem", level="strict",
                  cluster_key="leiden", min_reads=1, sec_col=None, mem_col=None, ambient=False, mask=None, basis="umap",
                  cmap="viridis", vmin=0, vmax=1, size=8, bg_size=4, bg_color="lightgray", ncols=None,
                  panel_size=(6, 5), titles=None, out=None):
    """Fraction per isotype on an embedding: gray background of all cells, then the group's cells colored.

    mode: "cell" (each informative cell's own fraction; noisy for B cells with 1-2 molecules) or
          "cluster" (every cell of the group colored by its cluster's pooled fraction for that group).
    fraction: "mem", "sec", or "both" (two rows).
    groups / group_key: e.g. ("IGHM","IGHA","IGHG") with igh_gene, or subclasses with c_call_VDJ_main.
    min_reads: cell mode only; cells need this many strict junction molecules.
    mask: restrict which cells are colored and pooled (background still shows all cells).
    ambient: ambient-corrected values (splitends.ambient.correct first); cells without an estimate are not colored.
    titles: optional {group: title prefix}.
    """
    import matplotlib.pyplot as plt
    import scanpy as sc

    o = adata.obs
    sec_col, mem_col = sec_col or f"igh_sec_{level}", mem_col or f"igh_mem_{level}"
    keep = np.ones(adata.n_obs, bool) if mask is None else np.asarray(mask, bool)
    if ambient:
        keep &= o.index.isin(with_ambient(o).index)
    fracs = ["mem", "sec"] if fraction == "both" else [fraction]
    groups = [g for g in groups if ((o[group_key] == g).values & keep).any()]
    ncols = ncols or len(groups)
    nrow_g = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrow_g * len(fracs), ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrow_g * len(fracs)),
                             squeeze=False)
    bg = _light(adata, basis, pd.DataFrame(index=adata.obs_names))
    n_mol = (o[sec_col] + o[mem_col])
    used = set()
    for k, g in enumerate(groups):
        in_g = (o[group_key] == g).values & keep
        if mode == "cell":
            sel = in_g & (n_mol.fillna(0).values >= min_reads)
            if ambient:
                n_ac = o.igh_sec_strict_ac + o.igh_mem_strict_ac
                sel &= (n_ac.fillna(0) > 0).values
                mf = (o.igh_mem_strict_ac / n_ac.where(n_ac > 0))[sel]
            else:
                mf = (o[mem_col] / n_mol.where(n_mol > 0))[sel]
        elif mode == "cluster":
            sel = in_g
            mf = cluster_fraction(o[keep], cluster_key=cluster_key, group_key=group_key, sec_col=sec_col,
                                  mem_col=mem_col, ambient=ambient).reindex(o.index)[sel]
        else:
            raise ValueError("mode must be 'cell' or 'cluster'")
        for i, fr in enumerate(fracs):
            r, c = (k // ncols) + i * nrow_g, k % ncols
            used.add((r, c))
            ax = axes[r, c]
            v = mf if fr == "mem" else 1 - mf
            sc.pl.embedding(bg, basis, ax=ax, show=False, size=bg_size, na_color=bg_color)
            lbl = "membrane" if fr == "mem" else "secreted"
            what = f"per cell ({level}, >= {min_reads} molecule)" if mode == "cell" else f"pooled per {cluster_key} cluster"
            what += ", ambient removed" if ambient else ""
            ttl = f"{(titles or {}).get(g, g)}: {lbl} fraction, n={int(sel.sum())}\n{what}"
            if sel.any():
                sub = _light(adata, basis, pd.DataFrame({"value": v.values}, index=o.index[sel]))
                sc.pl.embedding(sub, basis, color="value", ax=ax, show=False, size=size, vmin=vmin, vmax=vmax,
                                cmap=cmap, title=ttl)
            else:
                ax.set_title(f"{g}: no cells")
    for (r, c), ax in np.ndenumerate(axes):
        if (r, c) not in used:
            ax.axis("off")
    fig.tight_layout()
    return _save(fig, out)


# ======================================================================== violins
def violin_fraction(adata_or_obs, groupby="leiden", groups=DEFAULT_GROUPS, group_key="igh_gene", order=None,
                    labels=None, fraction="mem", level="strict", min_reads=1, min_cells=10, sec_col=None, mem_col=None,
                    ambient=False, mask=None, violin_color="0.88", point_color="#2166ac", point_size=1.5, point_alpha=0.25,
                    show_points=True, show_pooled=True, pooled_color="black", panel_size=(14, 4.3), seed=0, out=None):
    """Per-cell fraction by `groupby` (one row per isotype group), pooled fraction as a diamond.

    order: categories to show, in order (default: sorted); labels: {category: tick label}.
    min_reads: cells need this many strict junction molecules; min_cells: categories with fewer are dropped.
    ambient: per-cell values from the corrected *_ac columns; pooled values subtract summed expected ambient.
    """
    from .ambient import pooled as _pooled
    import matplotlib.pyplot as plt

    o = _obs(adata_or_obs)
    if mask is not None:
        o = o[np.asarray(mask, bool)]
    sec_col, mem_col = sec_col or f"igh_sec_{level}", mem_col or f"igh_mem_{level}"
    if ambient:
        o = with_ambient(o)
    o = o[o[group_key].isin(groups)].copy()
    o["_n"] = o[sec_col] + o[mem_col]
    o = o[o._n >= min_reads]
    if ambient:
        n_ac = o.igh_sec_strict_ac + o.igh_mem_strict_ac
        o = o[n_ac > 0].copy()
        o["_f"] = o.igh_mem_strict_ac / (o.igh_sec_strict_ac + o.igh_mem_strict_ac)
    else:
        o["_f"] = o[mem_col] / o._n
    if fraction == "sec":
        o["_f"] = 1 - o._f
    o["_c"] = o[groupby].astype(str)
    groups = [g for g in groups if (o[group_key] == g).any()]
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(groups), 1, figsize=(panel_size[0], panel_size[1] * len(groups)), sharey=True,
                             squeeze=False)
    lbl = "membrane" if fraction == "mem" else "secreted"
    for ax, g in zip(axes[:, 0], groups):
        d = o[o[group_key] == g]
        cats = [str(c) for c in (order or sorted(d._c.unique()))]
        cats = [c for c in cats if (d._c == c).sum() >= min_cells]
        for i, c in enumerate(cats):
            y = d.loc[d._c == c, "_f"].values
            if np.ptp(y) > 0:
                vp = ax.violinplot(y, positions=[i], widths=0.8, showextrema=False)
                for b in vp["bodies"]:
                    b.set_facecolor(violin_color)
                    b.set_edgecolor("0.4")
                    b.set_linewidth(0.8)
                    b.set_alpha(1)
            else:
                ax.hlines(y[0], i - 0.4, i + 0.4, color="0.4", lw=0.8)
            if show_points:
                ax.scatter(i + rng.uniform(-0.3, 0.3, len(y)), y, s=point_size, color=point_color, alpha=point_alpha,
                           lw=0, rasterized=True)
        pooled = []
        for c in cats:
            ps, pm = _pooled(d[d._c == c], sec_col, mem_col, ambient)
            pooled.append((pm if fraction == "mem" else ps) / (ps + pm) if ps + pm else np.nan)
        if show_pooled and cats:
            ax.scatter(range(len(cats)), pooled, marker="D", s=40, color=pooled_color, zorder=5, label="pooled")
            ax.legend(frameon=False, loc="upper right")
        ax.set_xticks(range(len(cats)), [f"{(labels or {}).get(c, c)}\nn={(d._c == c).sum()}\npooled {p:.2f}"
                                         for c, p in zip(cats, pooled)], fontsize=8)
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel(f"{lbl} fraction per cell")
        ax.set_title(f"{g}: per-cell {lbl} fraction by {groupby} (cells with >= {min_reads} junction molecule"
                     f"{', ambient removed' if ambient else ''})",
                     fontsize=11)
        _style(ax)
    fig.tight_layout()
    return _save(fig, out)


# ======================================================================== trajectories
def _num(s):
    return pd.to_numeric(s.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")


def trajectory(adata_or_obs, x, hue, groups=DEFAULT_GROUPS, group_key="igh_gene", fraction="mem",
               level="strict", sec_col=None, mem_col=None, ambient=False, min_cells=30, mask=None, palette=None,
               hue_labels=None,
               x_ticks=None, logx=True, ci=True, panel_size=(5.3, 4.5), title_suffix="", ylabel=None, out=None):
    """Pooled fraction per hue x x (e.g. donor x day), one panel per isotype group, Wilson 95% error bars.

    x: obs column; numbers are parsed from strings ("d14" -> 14).
    palette: {hue value: color}; hue_labels: {hue value: legend label}; x_ticks: {x value: tick label}.
    min_cells: points need this many cells with >= 1 junction molecule.
    sec_col / mem_col: substitute count columns.
    ambient: subtract summed expected ambient (splitends.ambient.correct) from each point's pooled counts.
    Returns (fig, table).
    """
    import matplotlib.pyplot as plt

    o = _obs(adata_or_obs)
    if mask is not None:
        o = o[np.asarray(mask, bool)]
    sec_col, mem_col = sec_col or f"igh_sec_{level}", mem_col or f"igh_mem_{level}"
    if ambient:
        o = with_ambient(o)
    o = o[o[group_key].isin(groups)].copy()
    o = o[(o[sec_col] + o[mem_col]) > 0]
    o["_x"], o["_h"] = _num(o[x]), o[hue].astype(str)
    o = o[o._x.notna()]
    agg = dict(cells=(sec_col, "size"), sec=(sec_col, "sum"), mem=(mem_col, "sum"))
    if ambient:
        agg.update(amb_sec=("igh_amb_sec", "sum"), amb_mem=("igh_amb_mem", "sum"))
    t = o.groupby([group_key, "_h", "_x"], observed=True).agg(**agg).reset_index()
    if ambient:
        t["sec_raw"], t["mem_raw"] = t.sec, t.mem
        t["sec"], t["mem"] = (t.sec - t.amb_sec).clip(lower=0), (t.mem - t.amb_mem).clip(lower=0)
    t = t[t.cells >= min_cells].rename(columns={"_h": hue, "_x": x})
    k = t.mem if fraction == "mem" else t.sec
    t["frac"] = k / (t.sec + t.mem)
    t["lo"], t["hi"] = wilson(k.round(), (t.sec + t.mem).round())
    hues = sorted(t[hue].unique())
    palette = palette or {h: LINE_COLORS[i % len(LINE_COLORS)] for i, h in enumerate(hues)}
    groups = [g for g in groups if (t[group_key] == g).any()]
    fig, axes = plt.subplots(1, len(groups), figsize=(panel_size[0] * len(groups), panel_size[1]), sharey=True,
                             squeeze=False)
    for ax, g in zip(axes[0], groups):
        for h in hues:
            d = t[(t[group_key] == g) & (t[hue] == h)].sort_values(x)
            if d.empty:
                continue
            yerr = [d.frac - d.lo, d.hi - d.frac] if ci else None
            ax.errorbar(d[x], d.frac, yerr=yerr, fmt="-o", color=palette.get(h, "0.4"), capsize=3, ms=6, lw=1.8,
                        label=(hue_labels or {}).get(h, h))
        if logx:
            ax.set_xscale("log")
        if x_ticks:
            ax.set_xticks(list(x_ticks), list(x_ticks.values()), rotation=45, fontsize=8)
            ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(x)
        ax.set_title(f"{g}{title_suffix}")
        _style(ax)
    axes[0, 0].set_ylabel(ylabel or f"{'membrane' if fraction == 'mem' else 'secreted'} fraction (pooled"
                          f"{', ambient removed' if ambient else ''})")
    axes[0, -1].legend(title=hue, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    return _save(fig, out), t


# ======================================================================== per-sample QC (used by process)
def coverage_qc(sites, depth, counts, title, out):
    """Per-sample Read 2 depth (MAPQ 255 line, all primary fill) + region UMI counts; headless (no pyplot)."""
    import matplotlib.ticker
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch, Rectangle

    COL = dict(mapq255=COVERAGE_COLOR, all="#d4d4d4", **FORM_COLORS)
    n = len(sites)
    hr = ([4, 0.45, 1.0] * n)[:-1]
    fig = Figure(figsize=(10, 3.6 * n))
    axes = fig.subplots(len(hr), 1, gridspec_kw=dict(height_ratios=hr, hspace=0.08))
    axes = np.atleast_1d(axes)
    for k in range(2, len(hr), 3):
        axes[k].axis("off")
    for j, (g, s) in enumerate(sites.items()):
        ax, tr = axes[3 * j], axes[3 * j + 1]
        D, minus, R0 = s["donor"], s["minus"], s["region"][0]
        rel = lambda pos: (D - pos) if minus else (pos - D)
        x = np.array([rel(R0 + i) for i in range(len(depth[g]["all"]))])
        o = np.argsort(x)
        ax.fill_between(x[o], depth[g]["all"][o], step="mid", color=COL["all"], lw=0, label="all primary")
        ax.plot(x[o], depth[g]["mapq255"][o], drawstyle="steps-mid", color=COL["mapq255"], lw=1.5, label="MAPQ 255")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, max(10, depth[g]["all"].max() * 1.5))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.axvline(0, color=INK, ls="--", lw=1)
        _style(ax)
        ax.tick_params(labelbottom=False)
        ax.set_ylabel("R2 depth (reads)", color=INK2)
        u = counts[g]["mapq255"]
        ux = lambda c: len(u[c]["ub"])
        ax.set_title(f"{g}   {s['chrom']}:{D:,} ({s['strand']}) = last shared base", loc="left", color=INK,
                     fontsize=11, pad=16)
        ax.text(0, 1.02, f"UMIs, MAPQ 255:  cross donor {ux('cross_donor')}  ·  donor→M1 splice {ux('donor_M1_splice')}"
                f"  ·  sec-only {ux('sec_only')}  ·  M exons {ux('mem_exons')}  ·  intron past pA {ux('intron_past_pA')}"
                f"  ·  last shared exon {ux('last_shared_exon')}", transform=ax.transAxes, va="bottom", fontsize=8.5,
                color=INK2)
        for e, c in [(e, COL["shared"]) for e in s["shared_exons"]] + [(s["sec_only"], COL["sec"])] + \
                    [(e, COL["mem"]) for e in s["mem_exons"]]:
            r0, r1 = sorted((rel(e[0]), rel(e[1])))
            tr.add_patch(Rectangle((r0 - 0.5, 0.15), r1 - r0 + 1, 0.7, color=c, lw=0))
        tr.axvline(0, color=INK, ls="--", lw=1)
        tr.set_ylim(0, 1)
        tr.set_yticks([])
        for sp in ("top", "right", "left"):
            tr.spines[sp].set_visible(False)
        tr.tick_params(colors=INK2)
        tr.set_xlim(ax.get_xlim())
    axes[-1].set_xlabel("nt from divergence point, transcript direction (<0 shared, >0 form-specific)", color=INK2,
                        fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    h += [Patch(color=COL[k]) for k in ("shared", "sec", "mem")]
    l += ["shared CH exons", "secreted-only", "membrane exons"]
    top, H = axes[0].get_position().y1, fig.get_figheight()
    fig.legend(h, l, frameon=False, fontsize=8.5, ncol=5, loc="lower left", bbox_to_anchor=(0.115, top + 0.45 / H),
               labelcolor=INK2)
    fig.text(0.125, top + 0.8 / H, title, color=INK, fontsize=12)
    fig.savefig(out, dpi=150, bbox_inches="tight")
