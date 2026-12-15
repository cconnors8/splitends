import gzip
import os
import re

import numpy as np
import pandas as pd
import pytest

import matplotlib

matplotlib.use("Agg")

from splitends import ambient, cli, datasets, merge, pl, process, samples, sites, tables


# ---------------------------------------------------------------- shared synthetic run
@pytest.fixture(scope="session")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    data = datasets.synthetic(str(d / "data"))
    out = str(d / "out")
    found, failed = process.process(data["root"], data["gtf"], out, keep=data["keep"], verbose=False)
    assert not failed and len(found) == 6
    import anndata as ad

    a = ad.read_h5ad(data["h5ad"])
    igh, rep = merge.merge(a, [out], outdir=os.path.join(out, "merge"), verbose=False)
    amb = ambient.estimate([out], verbose=False)
    ambient.correct(a, amb, verbose=False)
    return dict(data=data, out=out, adata=a, igh=igh, rep=rep, amb=amb, tmp=d)


def test_outputs_written(run):
    files = set(os.listdir(run["out"]))
    for f in ["igh_sites.tsv", "manifest.tsv", "all_samples.igh_counts.tsv"]:
        assert f in files
    for s in pd.read_csv(os.path.join(run["out"], "manifest.tsv"), sep="\t")["sample"]:
        for ext in ["igh_percell.tsv.gz", "igh_depth.tsv.gz", "igh_counts.tsv", "igh_coverage.png", "barcodes.tsv.gz"]:
            assert f"{s}.{ext}" in files
    assert os.listdir(os.path.join(run["out"], "_tmp")) == []


def test_reference_from_config(run):
    m = pd.read_csv(os.path.join(run["out"], "manifest.tsv"), sep="\t")
    assert (m.reference == "refdata-gex-GRCh38-2020-A").all()


def test_single_transcript_gene_skipped(run):
    s = sites.derive_sites(run["data"]["gtf"], ["IGHM", "IGHD"], verbose=False)
    assert "IGHM" in s and "IGHD" not in s


def test_merge_matches_all_cells(run):
    rep = run["rep"]
    assert (rep.matched_cells == rep.obs_cells).all() and (rep.bam_sample == rep.obs_sample).all()
    o = run["adata"].obs
    assert o.igh_gene.notna().all()
    assert (o.igh_library.astype(str) == o["sample"].astype(str)).all()


@pytest.mark.parametrize("layout", ["prefix", "barcode_col", "renamed_map", "renamed_fn", "case"])
def test_merge_matching_layouts(run, layout):
    """Same calls whatever the obs naming, given the right sample_key / sample_map / barcode_key."""
    o = run["adata"].obs[["sample", "c_call_VDJ_main"]].copy()
    bc = o.index.str[:16]
    kw = {}
    if layout == "prefix":                      # sampleA_AAAC..., barcode found by regex
        o.index = o["sample"].astype(str) + "_" + bc
    elif layout == "barcode_col":               # opaque obs_names, barcode in a column
        o["bc"], kw["barcode_key"] = bc + "-1", "bc"
        o.index = [f"cell{i}" for i in range(len(o))]
    elif layout in ("renamed_map", "renamed_fn"):  # obs sample names differ from Cell Ranger's
        o["lib"] = "L-" + o["sample"].astype(str).str.upper()
        kw["sample_key"] = "lib"
        kw["sample_map"] = ({s: "L-" + s.upper() for s in o["sample"].astype(str).unique()} if layout == "renamed_map"
                            else (lambda s: "L-" + s.upper()))
    elif layout == "case":                      # differs only in case / separators
        o["sample"] = o["sample"].astype(str).str.upper().str.replace("_", "-")
    igh, rep = merge.merge_percell(o, [run["out"]], verbose=False, **kw)
    ref = run["igh"]
    assert (rep.matched_cells == rep.obs_cells).all()
    assert np.array_equal(igh.igh_sec_strict.values, ref.igh_sec_strict.values)
    assert np.array_equal(igh.igh_mem_strict.values, ref.igh_mem_strict.values)


def test_merge_unmatched_and_errors(run):
    o = run["adata"].obs[["sample", "c_call_VDJ_main"]].copy()
    o["sample"] = o["sample"].astype(str).replace({"donor1_B_d14": "something_else"})
    igh, rep = merge.merge_percell(o, [run["out"]], verbose=False)
    assert set(rep.loc[rep.obs_sample == "NA", "bam_sample"]) == {"donor1_B_d14"}
    assert set(rep.loc[rep.bam_sample == "NA", "obs_sample"]) == {"something_else"}
    assert igh.loc[(o["sample"] == "something_else").values, "igh_sec_strict"].isna().all()
    with pytest.raises(KeyError):
        merge.merge_percell(o, [run["out"]], sample_key="batch", verbose=False)
    with pytest.raises(ValueError):  # two BAM samples onto one obs sample
        merge.merge_percell(o, [run["out"]], sample_map={"donor1_B_d14": "donor2_B_d45"}, verbose=False)


def test_merge_single_library(run, tmp_path):
    import shutil

    one = tmp_path / "one"
    one.mkdir()
    shutil.copy(os.path.join(run["out"], "donor2_B_d100.igh_percell.tsv.gz"), one)
    o = run["adata"].obs
    o = o[o["sample"] == "donor2_B_d100"][["c_call_VDJ_main"]].copy()
    o.index = o.index.str[:18]  # plain AAAC...-1
    igh, _ = merge.merge_percell(o, [str(one)], sample_key=None, verbose=False)
    assert igh.igh_sec_strict.notna().all()
    assert np.array_equal(igh.igh_sec_strict.values, run["igh"].loc[run["adata"].obs["sample"] == "donor2_B_d100",
                                                                    "igh_sec_strict"].values)


def _truth(ctype, day, g):
    return datasets.P_MEM[ctype][g] * (datasets.EARLY_B_FACTOR if (ctype == "B" and day == "d14") else 1.0)


def test_recovers_simulated_truth(run):
    """Ambient-corrected strict fractions recover the simulated membrane probabilities (IgA needs pooling)."""
    t = tables.fraction_table(run["adata"], by=["cell_type", "day"], ambient=True)
    for (subset, day, g), r in t.iterrows():
        assert abs(r.mem_frac - _truth(subset, day, g)) < 0.06, (subset, day, g, r.mem_frac)


def test_ambient_correction_reduces_error(run):
    t = tables.fraction_table(run["adata"], by=["cell_type", "day"], ambient=True).loc["B"]
    truth = np.array([_truth("B", d, g) for d, g in t.index])
    assert np.abs(t.mem_frac - truth).mean() < np.abs(t.mem_frac_raw - truth).mean()
    assert (t.mem_frac_raw < t.mem_frac).all()  # ambient is mostly secreted: raw membrane fractions read low


def test_barcode_table(run):
    b = pd.read_csv(os.path.join(run["out"], "donor1_B_d14.barcodes.tsv.gz"), sep="\t")
    kind = b.barcode.str[:2].map({"GT": "cell", "GG": "filtered", "CC": "empty", "TT": "low"})
    called = b.groupby(kind).cr_cell.mean()
    assert called["cell"] == 1 and called["filtered"] == 1 and called["empty"] == 0 and called["low"] == 0
    # antibody-capture counts (500 per barcode) are excluded from totals
    assert b[kind == "empty"].total_umis.max() <= 100 and b[kind == "cell"].total_umis.min() >= 2000


def test_soup_excludes_filtered_out_cells(run):
    """Called B cells missing from the AnnData (membrane-heavy IgM) must not enter the soup."""
    amb = run["amb"]
    assert (amb.n_empty == 600).all()
    tot = amb.groupby(level="gene")[["empty_sec", "empty_mem"]].sum()
    assert (tot.empty_mem / (tot.empty_sec + tot.empty_mem) < 0.06).all()  # simulated soup: 3% membrane


def test_barcodes_cli(run, tmp_path):
    d = run["data"]
    cli.main(["barcodes", "--root", d["root"], "--outdir", str(tmp_path / "bc"), "--run-regex=_ASC_"])
    assert sorted(os.listdir(tmp_path / "bc")) == ["_tmp", "donor1_ASC_d14.barcodes.tsv.gz", "donor2_ASC_d45.barcodes.tsv.gz"]


def test_iga_pooling_removes_cross_subclass_mismatch(run):
    o = run["adata"].obs
    iga1 = o[o.c_call_VDJ_main == "IGHA1"]
    assert not iga1.igh_mismatch_genes.astype(str).str.contains("IGHA2").any()
    assert (iga1.igh_gene == "IGHA").all()


def test_fraction_columns_consistent(run):
    o = run["adata"].obs
    ok = o.igh_informative
    f = o.igh_mem_strict / (o.igh_sec_strict + o.igh_mem_strict)
    assert np.allclose(o.loc[ok, "igh_mem_frac_strict"], f[ok])
    assert np.allclose(o.loc[ok, "igh_sec_frac_strict"], 1 - f[ok])


def test_read_igh_roundtrip(run):
    igh = merge.read_igh(os.path.join(run["out"], "merge", "igh_obs.tsv.gz"))
    assert igh.igh_informative.dtype == bool
    assert igh.igh_informative.sum() == run["igh"].igh_informative.sum()


# ---------------------------------------------------------------- exact read classification
def _bam(path, reads):
    import pysam

    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr14", "LN": 107043718}]}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with pysam.AlignmentFile(path, "wb", header=hdr) as o:
        for i, (st, cig, cb, ub, mapq, flag) in enumerate(sorted(reads)):
            r = pysam.AlignedSegment()
            r.query_name, r.reference_id, r.reference_start, r.cigarstring = f"r{i}", 0, st - 1, cig
            r.query_sequence = "A" * sum(int(n) for n, op in re.findall(r"(\d+)([MIS=X])", cig))
            r.mapping_quality, r.flag = mapq, flag
            tags = [("CB", cb), ("UR", ub)] + ([("UB", ub)] if ub != "noUB" else [])
            r.set_tags(tags)
            o.write(r)
    pysam.index(path)


@pytest.fixture
def iga1_gtf(tmp_path):
    """IGHA1 with the coordinates of the worked example in the strategy note (GRCh38, minus strand)."""
    rows = []
    for t, ex in [("mem", [(105708400, 105708700), (105707800, 105708100), (105707230, 105707560),
                           (105704367, 105704584), (105703995, 105704086)]),
                  ("sec", [(105708400, 105708700), (105707800, 105708100), (105707118, 105707560)])]:
        for s, e in ex:
            rows.append(f'chr14\tT\texon\t{s}\t{e}\t.\t-\t.\tgene_id "IGHA1"; transcript_id "A1_{t}"; gene_name "IGHA1";')
    p = tmp_path / "a.gtf"
    p.write_text("\n".join(rows) + "\n")
    return str(p)


def test_sites_match_worked_example(iga1_gtf):
    s = sites.derive_sites(iga1_gtf, ["IGHA1"], verbose=False)["IGHA1"]
    assert s["donor"] == 105707230
    assert s["sec_only"] == (105707118, 105707229)
    assert s["mem_exons"] == [(105704367, 105704584), (105703995, 105704086)]
    assert s["mem_intron"] == (105704585, 105707229)


def test_exact_calls(tmp_path, iga1_gtf):
    reads = [
        (105707200, "91M", "AAA-1", "U1", 255, 0),             # crosses donor -> secreted
        (105707200, "91M", "AAA-1", "U1", 255, 1024),          # PCR duplicate, same molecule
        (105704544, "41M2645N50M", "AAA-1", "U3", 255, 0),     # donor->M1 splice -> membrane
        (105704580, "5M2645N86M", "AAA-1", "U4", 255, 0),      # 5 nt anchor < 8 -> no strict call
        (105704000, "80M", "AAA-1", "U5", 3, 0),               # inside M2, multimapped -> mem_any (all) only
        (105705000, "91M", "AAA-1", "U6", 255, 0),             # intron past poly(A)
        (105707200, "91M", "AAA-1", "U7", 255, 1 | 2 | 64),    # Read 1 of a pair -> skipped
        (105707225, "91M", "AAA-1", "U10", 255, 0),            # only 5 nt past donor -> no strict call
        (105707150, "50M", "AAA-1", "U11", 255, 0),            # wholly inside tailpiece -> sec_any
        (105707200, "91M", "BBB-1", "X", 255, 0),              # conflict: same molecule secreted ...
        (105704544, "41M2645N50M", "BBB-1", "X", 255, 0),      # ... and membrane
    ]
    _bam(str(tmp_path / "bam" / "s.bam"), reads)
    S = sites.derive_sites(iga1_gtf, ["IGHA1"], verbose=False)
    out = tmp_path / "out"
    out.mkdir()
    process.process_bam(str(tmp_path / "bam" / "s.bam"), S, str(out), "S", plot=False, verbose=False)
    pc = pd.read_csv(out / "S.igh_percell.tsv.gz", sep="\t")
    assert set(pc.gene) == {"IGHA1", "IGHA"}  # pooled IgA row is written even with one subclass
    pc = pc[pc.gene == "IGHA1"].set_index(["barcode", "mapq"]).sort_index()
    a, b, al = pc.loc[("AAA-1", "mapq255")], pc.loc[("BBB-1", "mapq255")], pc.loc[("AAA-1", "all")]
    assert (a.igh_umis, a.sec_strict, a.mem_strict, a.conflict_strict) == (6, 1, 1, 0)  # U1 U3 U4 U6 U10 U11
    assert (a.sec_any, a.mem_any, a.intron_umis) == (2, 1, 1)
    assert (al.igh_umis, al.mem_any) == (7, 2)  # + U5 (MAPQ 3)
    assert (b.sec_strict, b.mem_strict, b.conflict_strict, b.conflict_any) == (0, 0, 1, 1)


def test_resolve_names():
    t = ["donor1_B_d14", "Donor2 B d45", "x_1", "X-1"]
    m = samples.resolve(["donor1_B_d14", "donor2-b-d45", "x.1", "run7", "lib9"], t, sample_map={"run7": "donor1_B_d14"})
    assert m == {"donor1_B_d14": "donor1_B_d14", "donor2-b-d45": "Donor2 B d45", "x.1": None,  # ambiguous
                 "run7": "donor1_B_d14", "lib9": None}


def test_cell_keys_barcode_layouts():
    bc = "ACGTACGTACGTACGT"
    o = pd.DataFrame({"sample": ["s"] * 4}, index=[f"{bc}-1", f"{bc}-1-0".replace(bc, "T" + bc[1:]),
                                                     f"s_{bc[::-1]}", f"s:{'G' + bc[1:]}x"])
    k = samples.cell_keys(o)
    assert list(k.barcode) == [bc, "T" + bc[1:], bc[::-1], "G" + bc[1:]]
    with pytest.raises(ValueError):
        samples.cell_keys(pd.DataFrame({"sample": ["s"]}, index=["cell1"]))


def test_wilson():
    lo, hi = tables.wilson([5, 0], [10, 0])
    assert np.isclose(lo[0], 0.2366, atol=1e-4) and np.isclose(hi[0], 0.7634, atol=1e-4)
    assert np.isnan(lo[1])


# ---------------------------------------------------------------- plots and CLI
@pytest.mark.parametrize("kw", [dict(mode="cell", fraction="both"), dict(mode="cluster", cmap="magma"),
                                dict(mode="cell", ambient=True), dict(mode="cluster", ambient=True),
                                dict(groups=["IGHM", "IGHA1", "IGHA2", "IGHG1"], group_key="c_call_VDJ_main",
                                     mode="cluster", ncols=2)])
def test_umap_fraction(run, kw, tmp_path):
    fig = pl.umap_fraction(run["adata"], out=str(tmp_path / "u.png"), **kw)
    assert (tmp_path / "u.png").exists() and fig.axes


def test_violin_and_trajectory(run, tmp_path):
    pl.violin_fraction(run["adata"], order=["0", "4", "1"], out=str(tmp_path / "v.png"))
    pl.violin_fraction(run["adata"], order=["0", "4", "1"], ambient=True, fraction="sec", out=str(tmp_path / "va.png"))
    is_b = run["adata"].obs.cell_type == "B"
    fig, ta = pl.trajectory(run["adata"], x="day", hue="donor", mask=is_b, min_cells=10, ambient=True)
    assert (ta.mem_raw >= ta.mem).all() and (ta.sec_raw >= ta.sec).all()
    fig, t = pl.trajectory(run["adata"], x="day", hue="donor", mask=is_b, min_cells=10,
                           x_ticks={14: "d14", 45: "d45", 100: "d100"}, out=str(tmp_path / "t.png"))
    assert (tmp_path / "v.png").exists() and (tmp_path / "t.png").exists()
    assert set(t.igh_gene) == {"IGHM", "IGHA", "IGHG"}


@pytest.mark.parametrize("gene,overlay,split", [("IGHM", False, None), ("IGHA", True, r"_(d\d+)$"),
                                                ("IGHG", True, lambda s: s.split("_")[0])])
def test_read_scheme(run, tmp_path, gene, overlay, split):
    pl.read_scheme(run["out"], run["data"]["gtf"], gene=gene, groups={"ASC": "_ASC_", "B": "_B_"}, split=split,
                   overlay=overlay, out=str(tmp_path / "s"), verbose=False)
    assert (tmp_path / "s.png").exists() and (tmp_path / "s.pdf").exists()


def test_cli(run, tmp_path):
    d = run["data"]
    cli.main(["process", "--root", d["root"], "--gtf", d["gtf"], "--outdir", str(tmp_path / "o"),
              "--run-regex=_B_", "--no-plot"])
    assert len(pd.read_csv(tmp_path / "o" / "manifest.tsv", sep="\t")) == 4
    cli.main(["merge", "--h5ad", d["h5ad"], "--percell-dir", str(tmp_path / "o"), "--outdir", str(tmp_path / "m")])
    igh = merge.read_igh(tmp_path / "m" / "igh_obs.tsv.gz")
    assert igh.loc[igh.index.str.contains("_ASC_"), "igh_umis"].isna().all()  # ASC libraries not processed -> NaN
    cli.main(["scheme", "--indir", str(tmp_path / "o"), "--gtf", d["gtf"], "--gene", "IGHM", "--overlay",
              "--split", "_(d[0-9]+)$", "--out", str(tmp_path / "sch")])
    assert (tmp_path / "sch.png").exists()


# ---- R objects (Seurat / SingleCellExperiment .rds) -------------------------------------------------------------

import shutil
import subprocess

from splitends import objects


def _r_has(pkg):
    if shutil.which("Rscript") is None:
        return False
    return subprocess.run(["Rscript", "-e", f"quit(status = !requireNamespace('{pkg}', quietly = TRUE))"],
                          capture_output=True).returncode == 0


R_PKG = {"seurat": "SeuratObject", "sce": "SingleCellExperiment"}
R_BUILD = {
    "seurat": "x <- SeuratObject::CreateSeuratObject(counts = m, meta.data = md)",
    "sce": "x <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = m), colData = S4Vectors::DataFrame(md, check.names = FALSE))",
}


def _make_rds(adata, kind, path):
    d = os.path.dirname(path)
    md_csv = os.path.join(d, "md.csv")
    adata.obs[["sample", "donor", "cell_type", "c_call_VDJ_main"]].to_csv(md_csv)
    code = f"""
md <- read.csv('{md_csv}', row.names = 1, check.names = FALSE, stringsAsFactors = TRUE)
m <- Matrix::Matrix(1, nrow = 2, ncol = nrow(md), dimnames = list(c('GENE1', 'GENE2'), rownames(md)), sparse = TRUE)
{R_BUILD[kind]}
saveRDS(x, '{path}')
"""
    r = subprocess.run(["Rscript", "--vanilla", "-e", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("kind", ["seurat", "sce"])
def test_merge_r_object(run, tmp_path, kind):
    if not _r_has(R_PKG[kind]):
        pytest.skip(f"R package {R_PKG[kind]} not available")
    rds = str(tmp_path / f"obj_{kind}.rds")
    _make_rds(run["adata"], kind, rds)
    assert objects.read_obs(rds).index.equals(run["adata"].obs_names)
    out = str(tmp_path / f"obj_{kind}_igh.rds")
    igh, rep = merge.merge(rds, [run["out"]], outdir=str(tmp_path / "m"), out=out, verbose=False)
    ref = run["igh"]
    assert (rep.matched_cells == rep.obs_cells).all()
    assert np.array_equal(igh.igh_sec_strict.values, ref.igh_sec_strict.values)
    back = objects.read_obs(out, fmt=kind)  # also checks the class
    assert np.array_equal(back.igh_mem_strict.astype(float).values, ref.igh_mem_strict.values)
    assert (back.igh_gene == ref.igh_gene.astype(str)).all()
    assert set(back.igh_informative) <= {"TRUE", "FALSE"}
    other = "sce" if kind == "seurat" else "seurat"
    with pytest.raises(RuntimeError, match=f"expected a {other}"):
        objects.read_obs(rds, fmt=other)


def test_merge_r_cli_ambient(run, tmp_path):
    if not _r_has("SeuratObject"):
        pytest.skip("SeuratObject not available")
    rds = str(tmp_path / "obj.rds")
    _make_rds(run["adata"], "seurat", rds)
    out = str(tmp_path / "obj_igh.rds")
    cli.main(["merge", "--obj", rds, "--percell-dir", run["out"], "--outdir", str(tmp_path / "m"), "--out", out,
              "--ambient"])
    back = objects.read_obs(out)
    ref = run["adata"].obs
    a, b = back.igh_mem_strict_ac.astype(float), ref.igh_mem_strict_ac
    assert np.allclose(a.values, b.values, equal_nan=True)
    assert os.path.exists(tmp_path / "m" / "ambient_estimate.tsv")


def test_merge_h5ad_out_and_detect(run, tmp_path):
    out = str(tmp_path / "with_igh.h5ad")
    merge.merge(run["data"]["h5ad"], [run["out"]], out=out, verbose=False)
    import anndata as ad

    a = ad.read_h5ad(out)
    assert np.array_equal(a.obs.igh_sec_strict.values, run["igh"].igh_sec_strict.values)
    with pytest.raises(ValueError, match="cannot tell the format"):
        objects.detect("obj.loom")
    assert objects.detect("x.RDS") == "rds" and objects.detect("x", fmt="sce") == "rds"
