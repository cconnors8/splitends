"""Synthetic data for tests and demos: cellranger-multi-style folders with BAMs, a GTF, and a matching AnnData.

Two donors x three days x {ASC library (~1% membrane), B-cell library (mostly membrane)}. Run folders and Cell Ranger
sample names are donor_celltype_day (e.g. donor1_B_d14); the AnnData has obs columns sample, donor, cell_type, day,
leiden, c_call_VDJ_main, and obs_names in scanpy-concat style (AAAC...-1-donor1_B_d14).
Mimics the real quirks: half of IgA1 membrane molecules are placed at IGHA2, IgG reads are spread across subclass
loci as multimappers (MAPQ 3), and every droplet carries ambient soup (Poisson mean AMBIENT_PER_DROPLET IGH
molecules, composition SOUP, mostly secreted), so raw B-cell membrane fractions read low and ambient-corrected ones
should recover P_MEM.
Each run also has Cell Ranger files: outs/multi/count/raw_feature_bc_matrix.h5 (2 genes + 1 antibody feature) and
per_sample_outs/<s>/count/sample_filtered_barcodes.csv. Per library: 600 empty droplets (10-100 UMIs), 300 low
barcodes (1-9 UMIs), and in B-cell libraries 60 called B cells that are NOT in the AnnData (as after V(D)J filtering)
with membrane-heavy IgM, which must not be mistaken for soup.
"""
import os
import random

import numpy as np
import pandas as pd

CHROM, CHROM_LEN = "chr14", 107_043_718
# gene: (5' anchor, hinge exon lengths, donor->M1 intron length); all minus strand
_GENES = {
    "IGHM": (105_860_000, [], 1800),
    "IGHA1": (105_710_000, [60], 2600),
    "IGHA2": (105_590_000, [60], 2600),
    "IGHG1": (105_745_000, [45], 800),
    "IGHG2": (105_645_000, [45], 1200),
    "IGHG3": (105_775_000, [45, 45, 45], 1600),
    "IGHG4": (105_630_000, [45], 1000),
}
# truth: membrane probability per molecule
P_MEM = {"ASC": {"IGHM": 0.02, "IGHA": 0.01, "IGHG": 0.005}, "B": {"IGHM": 0.75, "IGHA": 0.45, "IGHG": 0.65}}
EARLY_B_FACTOR = 0.6  # B-cell membrane probability is lower at d14
ISOTYPES = ["IGHM", "IGHA1", "IGHA2", "IGHG1", "IGHG3"]
# ambient soup: IGH molecules per droplet (Poisson mean, every droplet), isotype composition, membrane probability
AMBIENT_PER_DROPLET = 2.0
SOUP = {"IGHA1": 0.45, "IGHM": 0.30, "IGHG1": 0.20, "IGHG2": 0.05}
SOUP_P_MEM = 0.03


def _models():
    models = {}
    for g, (anchor, hinges, intron) in _GENES.items():
        parts = [(300, 200)] + [(h, 120) for h in hinges] + [(330, 150), (330, intron), (70, 300), (200, 0)]
        ex, hi = [], anchor
        for L, gap in parts:
            ex.append((hi - L + 1, hi))
            hi = hi - L - gap
        n_shared = len(parts) - 2
        last = ex[n_shared - 1]
        sec = ex[: n_shared - 1] + [(last[0] - 60, last[1])]
        models[g] = dict(mem=ex, sec=sec)
    return models


def _write_gtf(models, path):
    rows = []
    for g, m in models.items():
        for kind in ("mem", "sec"):
            for s, e in m[kind]:
                rows.append(f'{CHROM}\tsynthetic\texon\t{s}\t{e}\t.\t-\t.\tgene_id "{g}"; transcript_id "{g}_{kind}"; '
                            f'gene_name "{g}";')
    rows.append(f'{CHROM}\tsynthetic\texon\t105836000\t105836300\t.\t-\t.\tgene_id "IGHD"; transcript_id "IGHD_1"; '
                f'gene_name "IGHD";')
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")


def _tx_to_genome(exons, t0, L):
    """Minus-strand exons 5'->3'; transcript positions [t0, t0+L) -> (ref_start 1-based, cigar)."""
    segs, pos = [], 0
    for s, e in exons:
        n = e - s + 1
        a, b = max(t0, pos), min(t0 + L, pos + n)
        if b > a:
            segs.append((e - (b - pos) + 1, e - (a - pos)))
        pos += n
    segs.sort()
    cig, prev = [], None
    for lo, hi in segs:
        if prev is not None:
            cig.append(f"{lo - prev - 1}N")
        cig.append(f"{hi - lo + 1}M")
        prev = hi
    return segs[0][0], "".join(cig)


def barcode(kind, i):
    """Realistic 16-mer barcode: 2-base kind code + index in base 4 (AC/GT cells, GG filtered-out cells,
    CC empty droplets, TT near-empty)."""
    s = ""
    for _ in range(14):
        s = "ACGT"[i % 4] + s
        i //= 4
    return {"ASC": "AC", "B": "GT", "filtered": "GG", "empty": "CC", "low": "TT"}[kind] + s + "-1"


def _write_raw_h5(path, totals, rnd):
    """Minimal 10x HDF5 matrix: GENE1, GENE2 (Gene Expression) + ADT1 (Antibody Capture, 500 per barcode)."""
    import h5py

    os.makedirs(os.path.dirname(path), exist_ok=True)
    bcs = sorted(totals)
    data, indices, indptr = [], [], [0]
    for cb in bcs:
        t = totals[cb]
        a = rnd.randint(0, t)
        for i, v in enumerate([a, t - a, 500]):
            if v:
                data.append(v)
                indices.append(i)
        indptr.append(len(data))
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["barcodes"] = np.array(bcs, dtype="S")
        m["data"] = np.array(data, dtype=np.int32)
        m["indices"] = np.array(indices, dtype=np.int64)
        m["indptr"] = np.array(indptr, dtype=np.int64)
        m["shape"] = np.array([3, len(bcs)], dtype=np.int32)
        ft = m.create_group("features")
        ft["id"] = np.array([b"G1", b"G2", b"A1"])
        ft["name"] = np.array([b"GENE1", b"GENE2", b"ADT1"])
        ft["feature_type"] = np.array([b"Gene Expression", b"Gene Expression", b"Antibody Capture"])
        ft["genome"] = np.array([b"GRCh38", b"GRCh38", b""])


def synthetic(outdir, n_cells=150, seed=0):
    """Write synthetic data under `outdir`. Returns dict(root, gtf, h5ad, keep, adata); keep = text file of the
    sample names."""
    import anndata as ad
    import pysam
    import scipy.sparse as sp

    rnd = random.Random(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    models = _models()
    gtf = os.path.join(outdir, "genes.gtf")
    _write_gtf(models, gtf)
    root = os.path.join(outdir, "runs")
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": CHROM, "LN": CHROM_LEN}]}
    libs = [("donor1", "ASC", "d14"), ("donor1", "B", "d14"), ("donor2", "ASC", "d45"),
            ("donor2", "B", "d45"), ("donor1", "B", "d100"), ("donor2", "B", "d100")]
    obs_rows, umap = [], []
    for donor, ctype, day in libs:
        name = f"{donor}_{ctype}_{day}"
        reads = []

        def add_read(gene_locus, iso_kind, end, cb, ub, mapq):
            ex = models[gene_locus][iso_kind]
            T = sum(e - s + 1 for s, e in ex)
            end = min(max(end, 91), T)
            st, cig = _tx_to_genome(ex, end - 91, 91)
            r = pysam.AlignedSegment()
            r.query_name = f"{cb}:{ub}:{len(reads)}"
            r.reference_id, r.reference_start, r.cigarstring = 0, st - 1, cig
            r.query_sequence = "A" * 91
            r.mapping_quality = mapq
            r.set_tags([("CB", cb), ("UB", ub), ("UR", ub)])
            reads.append(r)

        def add_molecule(iso, kind, cb, ub):
            fam = "IGHA" if iso.startswith("IGHA") else ("IGHG" if iso.startswith("IGHG") else "IGHM")
            locus, mapq = iso, 255
            if fam == "IGHA" and kind == "mem" and iso == "IGHA1" and rnd.random() < 0.5:
                locus = "IGHA2"  # mis-placed membrane splice
            if fam == "IGHG" and rnd.random() < 0.5:
                locus, mapq = rnd.choice(["IGHG1", "IGHG2", "IGHG3", "IGHG4"]), 3
            ex = models[locus][kind]
            T = sum(e - s + 1 for s, e in ex)
            donor_t = sum(e - s + 1 for s, e in models[locus]["mem"][:-2])  # transcript position of the donor
            end = donor_t + rnd.randint(8, 60) if rnd.random() < 0.6 else rnd.randint(91, T)
            for _ in range(rnd.randint(1, 3)):
                add_read(locus, kind, end, cb, ub, mapq)

        totals, called = {}, []

        def add_soup(cb, n):
            for k in range(n):
                iso = rnd.choices(list(SOUP), weights=list(SOUP.values()))[0]
                add_molecule(iso, "mem" if rnd.random() < SOUP_P_MEM else "sec", cb, f"A{k:05d}")

        for i in range(n_cells):
            cb = barcode(ctype, i)
            iso = rnd.choice(ISOTYPES)
            fam = "IGHA" if iso.startswith("IGHA") else ("IGHG" if iso.startswith("IGHG") else "IGHM")
            n_mol = rnd.randint(40, 80) if ctype == "ASC" else rnd.randint(4, 12)
            pm = P_MEM[ctype][fam] * (EARLY_B_FACTOR if (ctype == "B" and day == "d14") else 1.0)
            for m in range(n_mol):
                add_molecule(iso, "mem" if rnd.random() < pm else "sec", cb, f"U{m:05d}")
            add_soup(cb, int(rng.poisson(AMBIENT_PER_DROPLET)))
            totals[cb], _ = rnd.randint(2000, 6000), called.append(cb)
            leiden = "1" if ctype == "ASC" else rnd.choice(["0", "0", "0", "4"])
            obs_rows.append(dict(cell=f"{cb}-{name}", sample=name, donor=donor, cell_type=ctype, day=day,
                                 leiden=leiden, c_call_VDJ_main=iso))
            c = {"1": (6, 0), "0": (-4, 2), "4": (-2, -3)}[leiden]
            umap.append(rng.normal(c, 1.0))
        if ctype == "B":  # called B cells missing from the AnnData (filtered out downstream)
            for i in range(60):
                cb = barcode("filtered", i)
                for m in range(rnd.randint(2, 4)):
                    add_molecule("IGHM", "mem" if rnd.random() < 0.9 else "sec", cb, f"U{m:05d}")
                add_soup(cb, int(rng.poisson(AMBIENT_PER_DROPLET)))
                totals[cb], _ = rnd.randint(1500, 3000), called.append(cb)
        for i in range(600):  # empty droplets
            cb = barcode("empty", i)
            add_soup(cb, int(rng.poisson(AMBIENT_PER_DROPLET)))
            totals[cb] = rnd.randint(10, 100)
        for i in range(300):  # near-empty barcodes below the empty-droplet UMI range
            cb = barcode("low", i)
            add_soup(cb, int(rng.poisson(AMBIENT_PER_DROPLET)))
            totals[cb] = rnd.randint(1, 9)

        d = os.path.join(root, name, "outs", "per_sample_outs", name, "count")
        os.makedirs(d, exist_ok=True)
        bam = os.path.join(d, "sample_alignments.bam")
        with pysam.AlignmentFile(bam, "wb", header=hdr) as o:
            for r in sorted(reads, key=lambda r: r.reference_start):
                o.write(r)
        pysam.index(bam)
        _write_raw_h5(os.path.join(root, name, "outs", "multi", "count", "raw_feature_bc_matrix.h5"), totals, rnd)
        with open(os.path.join(d, "sample_filtered_barcodes.csv"), "w") as f:
            f.write("sample_id,barcode\n" + "".join(f"{name},{cb}\n" for cb in called))
        with open(os.path.join(root, name, "outs", "config.csv"), "w") as f:
            f.write("[gene-expression]\nreference,/refs/refdata-gex-GRCh38-2020-A\n\n[vdj]\nreference,/refs/vdj\n")

    obs = pd.DataFrame(obs_rows).set_index("cell")
    for c in ("sample", "donor", "cell_type", "day", "leiden", "c_call_VDJ_main"):
        obs[c] = obs[c].astype("category")
    adata = ad.AnnData(X=sp.csr_matrix((len(obs), 5), dtype=np.float32), obs=obs,
                       obsm={"X_umap": np.vstack(umap)})
    h5ad = os.path.join(outdir, "synthetic.h5ad")
    adata.write_h5ad(h5ad)
    keep = os.path.join(outdir, "samples.txt")
    with open(keep, "w") as f:
        f.write("\n".join(sorted(obs["sample"].unique())) + "\n")
    return dict(root=root, gtf=gtf, h5ad=h5ad, keep=keep, adata=adata)
