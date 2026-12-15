"""Command line: `splitends process`, `splitends barcodes`, `splitends merge`, `splitends scheme`."""
import argparse
import sys

from .sites import DEFAULT_GENES


def _process(a):
    from .process import process

    _, failed = process(a.root, a.gtf, a.outdir, genes=a.genes.split(","), bam_name=a.bam_name,
                        run_regex=a.run_regex, keep=a.keep, sample_map=a.sample_map, overhang=a.overhang, tmpdir=a.tmpdir, plot=not a.no_plot,
                        barcodes=not a.no_barcodes)
    if failed:
        sys.exit(f"failed: {','.join(failed)}")


def _barcodes(a):
    from .ambient import barcodes

    barcodes(a.root, a.outdir, bam_name=a.bam_name, run_regex=a.run_regex, keep=a.keep, sample_map=a.sample_map,
             tmpdir=a.tmpdir)


def _merge(a):
    import os

    from . import ambient, objects
    from .merge import merge

    igh, _ = merge(a.obj, a.percell_dir, outdir=a.outdir, out=None if a.ambient else a.out, fmt=a.fmt,
                   sample_key=None if a.sample_key.lower() == "none" else a.sample_key, sample_map=a.sample_map,
                   barcode_key=a.barcode_key, barcode_regex=a.barcode_regex, vdj_col=a.vdj_col, mapq=a.mapq,
                   igg_mapq=a.igg_mapq)
    if a.ambient:
        amb = ambient.estimate(a.percell_dir, mapq=a.mapq, igg_mapq=a.igg_mapq)
        ambient.correct(igh, amb)
        amb.to_csv(os.path.join(a.outdir, "ambient_estimate.tsv"), sep="\t")
        igh.to_csv(os.path.join(a.outdir, "igh_obs.tsv.gz"), sep="\t")
        if a.out:
            objects.write(a.obj, igh, a.out, a.fmt)
            print(f"wrote {a.out}", file=sys.stderr)


def _scheme(a):
    import matplotlib

    matplotlib.use("Agg")
    from .plotting import read_scheme

    groups = dict(g.split("=", 1) for g in a.group) if a.group else None
    out = a.out or "igh_read_scheme_" + a.gene + ("_split" if a.split else "") + ("_overlay" if a.overlay else "")
    read_scheme(a.indir, a.gtf, gene=a.gene, groups=groups, split=a.split, overlay=a.overlay, mapq=a.mapq, out=out)
    print(f"wrote {out}.png / .pdf" if "." not in out.rsplit("/", 1)[-1] else f"wrote {out}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="splitends", description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("process", help="BAMs -> per-sample and per-cell tables")
    p.add_argument("--root", nargs="+", required=True, help="folder(s) of cellranger multi runs: local or s3://bucket/prefix")
    p.add_argument("--gtf", required=True, help="genes.gtf(.gz) of the Cell Ranger reference, local or s3://")
    p.add_argument("--outdir", required=True)
    p.add_argument("--genes", default=",".join(DEFAULT_GENES))
    p.add_argument("--bam-name", default="sample_alignments.bam")
    p.add_argument("--run-regex", default=None,
                   help="only run folders matching this regex; for a pattern starting with '-' write --run-regex='-x$'")
    p.add_argument("--keep", default=None, help="text file of sample names to process (one per line)")
    p.add_argument("--sample-map", default=None, help="two-column file: BAM sample name, name used in --keep / the AnnData")
    p.add_argument("--overhang", type=int, default=8, help="min aligned nt on each side of the donor / splice")
    p.add_argument("--tmpdir", default=None, help="where S3 BAMs are copied one at a time (default <outdir>/_tmp)")
    p.add_argument("--no-plot", action="store_true", help="skip the per-sample coverage PNG")
    p.add_argument("--no-barcodes", action="store_true", help="skip the barcode table (needed for ambient correction)")
    p.set_defaults(func=_process)

    b = sp.add_parser("barcodes", help="barcode tables (Cell Ranger raw matrix + cell calls) for runs already processed")
    b.add_argument("--root", nargs="+", required=True)
    b.add_argument("--outdir", required=True, help="the same --outdir the process run used")
    b.add_argument("--bam-name", default="sample_alignments.bam")
    b.add_argument("--run-regex", default=None)
    b.add_argument("--keep", default=None)
    b.add_argument("--sample-map", default=None)
    b.add_argument("--tmpdir", default=None)
    b.set_defaults(func=_barcodes)

    m = sp.add_parser("merge", help="per-cell tables -> igh_obs.tsv.gz for an AnnData, Seurat or SCE object")
    m.add_argument("--obj", "--h5ad", dest="obj", required=True,
                   help=".h5ad, or .rds with a Seurat or SingleCellExperiment object (needs Rscript); local or s3://")
    m.add_argument("--fmt", default="auto", choices=["auto", "h5ad", "rds", "seurat", "sce"],
                   help="object format; auto = from the file ending")
    m.add_argument("--percell-dir", nargs="+", required=True, help="--outdir(s) of splitends process")
    m.add_argument("--outdir", required=True)
    m.add_argument("--out", default=None, help="also write a copy of the object with the igh_* columns added")
    m.add_argument("--ambient", action="store_true",
                   help="also estimate ambient from empty droplets and add the corrected columns")
    m.add_argument("--sample-key", default="sample", help="obs column with each cell's library; 'none' for one library")
    m.add_argument("--sample-map", default=None, help="two-column file: BAM sample name, obs sample value")
    m.add_argument("--barcode-key", default=None, help="obs column with the cell barcode (default: found in obs_names)")
    m.add_argument("--barcode-regex", default=r"([ACGT]{16})", help="one capture group: the barcode")
    m.add_argument("--vdj-col", default="c_call_VDJ_main")
    m.add_argument("--mapq", default="mapq255", help="MAPQ set for non-IgG genes")
    m.add_argument("--igg-mapq", default="all", help="MAPQ set for pooled IGHG")
    m.set_defaults(func=_merge)

    s = sp.add_parser("scheme", help="read-placement figure for one gene")
    s.add_argument("--indir", nargs="+", required=True, help="--outdir(s) of splitends process")
    s.add_argument("--gtf", required=True)
    s.add_argument("--gene", default="IGHM", help="IGHM, IGHA1, ..., IGHG / IGHA for subclasses pooled")
    s.add_argument("--group", action="append", default=None, help="NAME=REGEX on sample name; repeat per group")
    s.add_argument("--split", default=None, help="regex on sample names; captured groups label the split (e.g. '_(d[0-9]+)$')")
    s.add_argument("--mapq", default=None, choices=["mapq255", "all"])
    s.add_argument("--overlay", action="store_true")
    s.add_argument("--out", default=None, help="path without extension -> .png and .pdf; with extension -> that file")
    s.set_defaults(func=_scheme)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
