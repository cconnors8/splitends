"""Run the whole pipeline on synthetic data: python examples/quickstart.py  ->  splitends_demo/"""
import os

import matplotlib

matplotlib.use("Agg")
import anndata as ad

from splitends import ambient, datasets, merge, pl, process, tables

OUT = "splitends_demo"
os.makedirs(f"{OUT}/figs", exist_ok=True)

d = datasets.synthetic(f"{OUT}/data")                                   # BAMs in multi layout + GTF + h5ad
process.process(d["root"], d["gtf"], f"{OUT}/processed", keep=d["keep"])
adata = ad.read_h5ad(d["h5ad"])
merge.merge(adata, [f"{OUT}/processed"], sample_key="sample", outdir=f"{OUT}/merge")

is_B = adata.obs.cell_type == "B"
amb = ambient.estimate([f"{OUT}/processed"])                           # ambient per droplet from empty droplets
ambient.correct(adata, amb)
print(tables.fraction_table(adata, by=["cell_type", "day"], ambient=True).round(3).to_string())

pl.umap_fraction(adata, mode="cell", fraction="both", out=f"{OUT}/figs/umap_per_cell.png")
pl.umap_fraction(adata, mode="cluster", cmap="magma", out=f"{OUT}/figs/umap_per_cluster.png")
pl.umap_fraction(adata, mode="cluster", cmap="magma", ambient=True, out=f"{OUT}/figs/umap_per_cluster_ambient.png")
pl.umap_fraction(adata, group_key="c_call_VDJ_main", groups=["IGHM", "IGHA1", "IGHA2", "IGHG1", "IGHG3"],
                 mode="cluster", ncols=3, cmap="plasma", out=f"{OUT}/figs/umap_subclass.png")
pl.violin_fraction(adata, groupby="leiden", order=["0", "4", "1"],
                   labels={"0": "memory", "4": "activated", "1": "ASC"}, out=f"{OUT}/figs/violin.png")
pl.trajectory(adata, x="day", hue="donor", mask=is_B, min_cells=10, ambient=True,
              x_ticks={14: "d14", 45: "d45", 100: "d100"}, out=f"{OUT}/figs/trajectory.png")
for g in ["IGHM", "IGHA", "IGHG"]:
    pl.read_scheme(f"{OUT}/processed", d["gtf"], gene=g, groups={"ASC": "_ASC_", "B cell": "_B_"},
                   out=f"{OUT}/figs/scheme_{g}")
    pl.read_scheme(f"{OUT}/processed", d["gtf"], gene=g, groups={"ASC": "_ASC_", "B cell": "_B_"}, overlay=True,
                   out=f"{OUT}/figs/scheme_{g}_overlay")
print(f"figures in {OUT}/figs")
