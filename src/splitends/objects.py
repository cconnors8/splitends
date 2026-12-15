"""Read cell metadata from, and write igh_* columns back to, single-cell objects on disk.

Formats, detected from the file ending or given with fmt=:
  .h5ad  AnnData (Python; anndata)
  .rds   Seurat or SingleCellExperiment (R; read and written with Rscript, which must be on PATH with SeuratObject
         or SingleCellExperiment installed, as needed to load the object)
fmt="seurat" / "sce" also checks that the .rds holds that class. Paths may be local or s3:// (read only).
"""
import os
import shutil
import subprocess
import tempfile

import pandas as pd

from . import _io

FMTS = ("auto", "h5ad", "rds", "seurat", "sce")

_R_LOAD = r"""
args <- commandArgs(trailingOnly = TRUE)
x <- readRDS(args[1])
pkg <- attr(class(x), "package")
if (!is.null(pkg)) suppressPackageStartupMessages(requireNamespace(pkg, quietly = TRUE))
kind <- if (methods::is(x, "Seurat")) "seurat" else if (methods::is(x, "SingleCellExperiment")) "sce" else
  stop("not a Seurat or SingleCellExperiment object (class: ", paste(class(x), collapse = ", "), ")")
want <- args[2]
if (want %in% c("seurat", "sce") && want != kind) stop("expected a ", want, " object, found ", kind)
cells <- colnames(x)
if (is.null(cells)) stop("the object has no cell names (colnames)")
"""

_R_READ = _R_LOAD + r"""
md <- if (kind == "seurat") x@meta.data else as.data.frame(SummarizedExperiment::colData(x))
md <- data.frame(.cell = cells, md[cells, , drop = FALSE], check.names = FALSE, stringsAsFactors = FALSE)
utils::write.csv(md, args[3], row.names = FALSE)
cat(kind)
"""

_R_WRITE = _R_LOAD + r"""
df <- utils::read.delim(args[3], check.names = FALSE, stringsAsFactors = FALSE, row.names = 1,
                        na.strings = "NA", colClasses = c(igh_gene = "character", igh_library = "character",
                                                          igh_mismatch_genes = "character"))
miss <- setdiff(cells, rownames(df))
if (length(miss)) stop(length(miss), " cells of the object are not in the table, e.g. ", miss[1])
df <- df[cells, , drop = FALSE]
if (kind == "seurat") {
  x <- SeuratObject::AddMetaData(x, df)
} else {
  cd <- SummarizedExperiment::colData(x)
  for (c in names(df)) cd[[c]] <- df[[c]]
  SummarizedExperiment::colData(x) <- cd
}
saveRDS(x, args[4])
cat(kind)
"""


def detect(path, fmt="auto"):
    """'h5ad' or 'rds' from fmt or the file ending."""
    if fmt not in FMTS:
        raise ValueError(f"fmt must be one of {FMTS}")
    if fmt in ("rds", "seurat", "sce"):
        return "rds"
    if fmt == "h5ad":
        return "h5ad"
    p = str(path).lower()
    if p.endswith(".h5ad"):
        return "h5ad"
    if p.endswith(".rds"):
        return "rds"
    raise ValueError(f"cannot tell the format of {path!r} from its ending; use .h5ad or .rds, or pass fmt=")


def _rscript(code, *args):
    exe = shutil.which("Rscript")
    if exe is None:
        raise RuntimeError("reading or writing .rds needs R: Rscript was not found on PATH")
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as f:
        f.write(code)
    try:
        r = subprocess.run([exe, "--vanilla", f.name, *map(str, args)], capture_output=True, text=True)
    finally:
        os.unlink(f.name)
    if r.returncode != 0:
        raise RuntimeError(f"Rscript failed:\n{r.stderr.strip()}")
    return r.stdout.strip().splitlines()[-1]


def read_obs(path, fmt="auto"):
    """Cell metadata as a DataFrame indexed by cell name (obs of an AnnData, meta.data of a Seurat object,
    colData of a SingleCellExperiment)."""
    kind = detect(path, fmt)
    local = _io.local_copy(path)
    if kind == "h5ad":
        import anndata as ad

        return ad.read_h5ad(local, backed="r").obs.copy()
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "meta.csv")
        _rscript(_R_READ, local, fmt, csv)
        md = pd.read_csv(csv, dtype=str, keep_default_na=True)
    obs = md.set_index(".cell")
    obs.index.name = None
    return obs


def write(path, igh, out, fmt="auto"):
    """Copy the object at `path` to `out` with the columns of `igh` added (same format as the input).
    `igh` is indexed by cell name, as returned by merge.merge; every cell of the object must be in it."""
    kind = detect(path, fmt)
    local = _io.local_copy(path)
    if kind == "h5ad":
        import anndata as ad

        from .merge import attach

        a = ad.read_h5ad(local)
        attach(a, igh)
        a.write_h5ad(out)
        return out
    t = igh.copy()
    for c in t.columns:
        if t[c].dtype == bool:
            t[c] = t[c].map({True: "TRUE", False: "FALSE"})
    with tempfile.TemporaryDirectory() as d:
        tsv = os.path.join(d, "igh.tsv")
        t.to_csv(tsv, sep="\t", na_rep="NA")
        _rscript(_R_WRITE, local, fmt, tsv, out)
    return out
