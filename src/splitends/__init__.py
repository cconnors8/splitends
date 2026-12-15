"""SplitEnd5′ (splitends): secreted vs membrane immunoglobulin heavy-chain calls from 10x 5' GEX BAMs.

    from splitends import process, merge, tables, pl
    process.process(roots, gtf, outdir, ...)          # BAM -> per-sample / per-cell tables
    igh, report = merge.merge(adata, [outdir], sample_key="sample")  # per-cell tables -> adata.obs igh_* columns
    tables.fraction_table(adata, by="cell_type")      # pooled fractions with Wilson intervals
    pl.umap_fraction(adata, mode="cluster")           # plots
"""
from . import ambient, merge, objects, process, samples, sites, tables
from . import plotting as pl

__version__ = "0.2.0"
__all__ = ["process", "merge", "objects", "samples", "ambient", "sites", "tables", "pl"]
