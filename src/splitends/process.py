"""BAM -> per-sample tables (read placement, depth, per-cell secreted / membrane calls).

Finds every `sample_alignments.bam` (+ .bai/.csi) under one or more roots (local folders or s3://bucket/prefix),
e.g. a folder of cellranger multi runs, and writes to `outdir`:

  igh_sites.tsv                junction sites per gene, from the GTF (same for every sample)
  manifest.tsv                 sample, run, BAM, index, GEX reference from the run's outs/config.csv
  {sample}.igh_depth.tsv.gz    per-base Read 2 depth, MAPQ 255 and all primary
  {sample}.igh_counts.tsv      reads and UMIs per region class (library level)
  {sample}.igh_percell.tsv.gz  per barcode x gene x MAPQ set: UMIs per call (all barcodes, incl. empty droplets)
  {sample}.igh_coverage.png    (plot=True)
  all_samples.igh_counts.tsv

Molecule calls (per cell barcode + UMI):
  strict secreted  a read runs unbroken across the donor into the tailpiece, >= `overhang` nt each side
  strict membrane  a read is spliced exactly donor -> M1 acceptor, >= `overhang` nt each side
  *_any            strict, plus reads lying wholly inside the tailpiece / membrane exons
  conflict_*       molecule has both a secreted and a membrane read; counted only here
Pooled rows IGHG (IgG1-4) and IGHA (IgA1-2) combine subclasses by molecule, because near-identical subclass
sequence makes the aligner place reads of one molecule at different subclass loci.
"""
import gzip
import os
import re
import sys
import tempfile
from collections import defaultdict

import numpy as np

from . import _io, samples
from .sites import DEFAULT_GENES, derive_sites, write_sites

CLASSES = ["region", "last_shared_exon", "cross_donor", "sec_only", "donor_M1_splice",
           "donor_other_splice", "intron_past_pA", "mem_exons"]
COUNTS_HEADER = ("sample\treference\tgene\tmapq\tclass\treads\tantisense_reads\treads_with_CB\treads_CB_noUB"
                 "\tumis_CB_UB\tumis_CB_UR\n")
PERCELL_HEADER = ("sample\tbarcode\tgene\tmapq\tigh_umis\tsec_strict\tmem_strict\tconflict_strict"
                  "\tsec_any\tmem_any\tconflict_any\tintron_umis\traw_umi_only\n")
POOLED_FAMILIES = ("IGHG", "IGHA")
B_ANY, B_SECS, B_MEMS, B_SECIN, B_MEMIN, B_INTRON = 1, 2, 4, 8, 16, 32


def _log(msg, verbose=True):
    if verbose:
        print(msg, file=sys.stderr)


# ---------------------------------------------------------------- discovery
def _gex_reference(cfg):
    sec = None
    for line in _io.read_text(cfg).splitlines():
        line = line.strip()
        if line.startswith("["):
            sec = line.lower()
            continue
        k, _, v = line.partition(",")
        if sec == "[gene-expression]" and k.strip().lower() == "reference":
            return os.path.basename(v.strip().rstrip("/"))
    return "NA"


def _run_files(f, files):
    """For a BAM inside a cellranger outs/ folder: the raw feature-barcode matrix (multi/count/ in Cell Ranger 7-9,
    outs/ top level in 10) and every sample_filtered_barcodes.csv under outs/per_sample_outs/ (all samples of the
    run, so multiplexed runs get the union of cell calls)."""
    if "/outs/" not in f:
        return None, []
    outs = f[: f.index("/outs/") + 5]
    raw = next((c for c in (outs + "/multi/count/raw_feature_bc_matrix.h5", outs + "/raw_feature_bc_matrix.h5")
                if c in files), None)
    if raw is None:
        raw = next((x for x in sorted(files) if x.startswith(outs + "/") and x.endswith("/raw_feature_bc_matrix.h5")), None)
    called = sorted(x for x in files if x.startswith(outs + "/per_sample_outs/") and x.endswith("/sample_filtered_barcodes.csv"))
    return raw, called


def read_names(x):
    """Iterable of names, or a text file with one per line."""
    if isinstance(x, (str, os.PathLike)):
        return [l.strip() for l in _io.read_text(str(x)).splitlines() if l.strip()]
    return [str(n) for n in x]


def find_bams(roots, bam_name="sample_alignments.bam", run_regex=None, keep=None, sample_map=None, verbose=True):
    """Find BAMs under `roots`. Returns a list of dicts (sample, run, ps, bam, index, reference, raw_h5, called).

    Sample name = run folder name, or run__<per_sample_outs name> when a multi run holds several samples.
    run_regex: only run folders (first folder under a root) matching this regex.
    keep: sample names to process (iterable, or a text file with one per line), e.g. the AnnData's sample column;
          matched to BAM sample names as in the merge (sample_map, then exact, then ignoring case and - _ .).
    """
    roots = [roots] if isinstance(roots, str) else list(roots)
    found = []
    for root in roots:
        root = str(root).rstrip("/")
        files = _io.list_files(root)
        for f in sorted(files):
            if os.path.basename(f) != bam_name:
                continue
            idx = next((f + x for x in (".bai", ".csi") if f + x in files), None)
            if idx is None:
                _log(f"WARNING no index for {f}, skipped", verbose)
                continue
            rel = f[len(root) + 1:].split("/")
            ps = rel[rel.index("per_sample_outs") + 1] if "per_sample_outs" in rel else rel[-2]
            run = rel[0] if len(rel) > 1 and rel[0] not in ("outs", "per_sample_outs") else os.path.basename(root)
            cfg = f[: f.index("/per_sample_outs/")] + "/config.csv" if "/per_sample_outs/" in f else None
            raw, called = _run_files(f, files)
            found.append(dict(run=run, ps=ps, bam=f, index=idx, reference=_gex_reference(cfg) if cfg in files else "NA",
                              raw_h5=raw, called=called))
    if run_regex:
        skip = sorted({x["run"] for x in found if not re.search(run_regex, x["run"])})
        found = [x for x in found if re.search(run_regex, x["run"])]
        _log(f"run_regex: {len(skip)} run folders skipped", verbose)
    n_per_run = defaultdict(int)
    for x in found:
        n_per_run[x["run"]] += 1
    for x in found:
        x["sample"] = x["run"] if n_per_run[x["run"]] == 1 else f"{x['run']}__{x['ps']}"
    names = [x["sample"] for x in found]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise ValueError(f"duplicate sample names across roots: {dups}")
    if keep is not None:
        keep = read_names(keep)
        m = samples.resolve(names, keep, sample_map)
        dropped = [s for s in names if m[s] is None]
        found = [x for x in found if m[x["sample"]] is not None]
        _log(f"keep: {len(found)} BAMs match, {len(dropped)} skipped: {', '.join(dropped)}", verbose)
        missing = sorted(set(keep) - set(m.values()))
        if missing:
            _log(f"keep: no BAM for: {', '.join(missing)}", verbose)
    return found


# ---------------------------------------------------------------- read classification
def _overlaps(blocks, x):  # x 1-based incl, blocks 0-based half-open
    return any(b0 < x[1] and b1 > x[0] - 1 for b0, b1 in blocks)


def _segments(r):
    """Split at N: segments [(ref_start0, ref_end0, aligned_nt)], introns [(start0, end0)] half-open."""
    pos = s0 = r.reference_start
    n_al, segs, introns = 0, [], []
    for op, n in r.cigartuples:
        if op in (0, 7, 8):
            pos += n
            n_al += n
        elif op == 2:
            pos += n
        elif op == 3:
            segs.append((s0, pos, n_al))
            introns.append((pos, pos + n))
            pos += n
            s0, n_al = pos, 0
    segs.append((s0, pos, n_al))
    return segs, introns


def _scan(bam, sites, overhang):
    newc = lambda: dict(reads=0, antisense=0, cb=0, cb_noUB=0, ub=set(), ur=set())
    counts, depth, pcs = {}, {}, {}
    n_r1 = n_paired = 0
    OV = overhang
    for g, s in sites.items():
        chrom, minus, D = s["chrom"], s["minus"], s["donor"]
        R0, R1 = s["region"]
        L = R1 - R0 + 1
        diff = {m: np.zeros(L + 1, dtype=np.int64) for m in ("mapq255", "all")}
        C = {m: {c: newc() for c in CLASSES} for m in ("mapq255", "all")}
        lo, hi = (D - 2, D - 1) if minus else (D - 1, D)  # 0-based: last shared base and next 3' base
        mi0, mi1 = s["mem_intron"][0] - 1, s["mem_intron"][1]  # 0-based half-open
        ends3 = [s["last_shared_exon"]] + s["mem_exons"]
        A0, A1 = min(e[0] for e in ends3) - 1, max(e[1] for e in ends3)
        PC = defaultdict(int)  # (CB, UMI) -> bit flags; low 6 bits all primary, next 6 MAPQ 255

        for r in bam.fetch(chrom, R0 - 1, R1):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_qcfail:
                continue
            if r.is_paired:
                n_paired += 1
                if r.is_read1:
                    n_r1 += 1
                    continue
            mq = ("all", "mapq255") if r.mapping_quality == 255 else ("all",)
            blocks = r.get_blocks()
            for b0, b1 in blocks:
                x0, x1 = max(b0, R0 - 1) - (R0 - 1), min(b1, R1) - (R0 - 1)
                if x1 > x0:
                    for m in mq:
                        diff[m][x0] += 1
                        diff[m][x1] -= 1

            hit = ["region"]
            sec_in = mem_in = False
            if r.reference_end > A0 and r.reference_start < A1:
                segs, introns = _segments(r)
                if _overlaps(blocks, s["last_shared_exon"]):
                    hit.append("last_shared_exon")
                if any(s0 <= lo - OV + 1 and s1 >= hi + OV for s0, s1, _ in segs):
                    hit.append("cross_donor")
                if _overlaps(blocks, s["sec_only"]):
                    hit.append("sec_only")
                for j, (i0, i1) in enumerate(introns):
                    if segs[j][2] < OV or segs[j + 1][2] < OV:
                        continue
                    if (i0, i1) == (mi0, mi1):
                        hit.append("donor_M1_splice")
                    elif (i1 == D - 1) if minus else (i0 == D):
                        hit.append("donor_other_splice")
                if _overlaps(blocks, s["intron_past_pA"]):
                    hit.append("intron_past_pA")
                if any(_overlaps(blocks, e) for e in s["mem_exons"]):
                    hit.append("mem_exons")
                sec_in = all(b0 >= s["sec_only"][0] - 1 and b1 <= s["sec_only"][1] for b0, b1 in blocks)
                mem_in = all(any(b0 >= e[0] - 1 and b1 <= e[1] for e in s["mem_exons"]) for b0, b1 in blocks)

            cb = r.get_tag("CB") if r.has_tag("CB") else None
            ub = r.get_tag("UB") if r.has_tag("UB") else None
            ur = r.get_tag("UR") if r.has_tag("UR") else None
            anti = r.is_reverse != minus
            if cb and (ub or ur):
                f = (B_ANY | B_SECS * ("cross_donor" in hit) | B_MEMS * ("donor_M1_splice" in hit)
                     | B_SECIN * sec_in | B_MEMIN * mem_in | B_INTRON * ("intron_past_pA" in hit))
                PC[cb, ub or "raw:" + ur] |= f | (f << 6 if r.mapping_quality == 255 else 0)
            for m in mq:
                for c in set(hit):
                    x = C[m][c]
                    x["reads"] += 1
                    x["antisense"] += anti
                    if cb:
                        x["cb"] += 1
                        if ub:
                            x["ub"].add((cb, ub))
                        else:
                            x["cb_noUB"] += 1
                        if ur:
                            x["ur"].add((cb, ur))
        counts[g], pcs[g] = C, PC
        depth[g] = {m: np.cumsum(diff[m])[:L] for m in diff}

    for fam in POOLED_FAMILIES:
        members = [g for g in pcs if g.startswith(fam) and g != fam]
        if members:
            pool = defaultdict(int)
            for g in members:
                for k, v in pcs[g].items():
                    pool[k] |= v
            pcs[fam] = pool
    return counts, depth, pcs, n_paired, n_r1


def _write_percell(pcs, path, sample):
    with gzip.open(path, "wt") as o:
        o.write(PERCELL_HEADER)
        for g, PC in pcs.items():
            agg = {}
            for (cb, umi), v in PC.items():
                for lvl, sh in (("all", 0), ("mapq255", 6)):
                    m = (v >> sh) & 63
                    if not m:
                        continue
                    x = agg.setdefault((cb, lvl), [0] * 9)
                    ss, ms = bool(m & B_SECS), bool(m & B_MEMS)
                    sa, ma = ss or bool(m & B_SECIN), ms or bool(m & B_MEMIN)
                    x[0] += 1
                    if ss and ms:
                        x[3] += 1
                    else:
                        x[1] += ss
                        x[2] += ms
                    if sa and ma:
                        x[6] += 1
                    else:
                        x[4] += sa
                        x[5] += ma
                    x[7] += bool(m & B_INTRON)
                    x[8] += umi.startswith("raw:")
            for (cb, lvl), x in agg.items():
                o.write(f"{sample}\t{cb}\t{g}\t{lvl}\t" + "\t".join(map(str, x)) + "\n")


def process_bam(bam_path, sites, outdir, sample, index_path=None, reference="NA", overhang=8, plot=True,
                tmpdir=None, verbose=True):
    """Process one BAM (local or s3://; S3 files are copied to `tmpdir` and deleted after). Returns counts rows."""
    import pysam

    tmp = []
    if _io.is_s3(bam_path):
        d = tempfile.mkdtemp(dir=tmpdir)
        idx_src = index_path or bam_path + ".bai"
        for src, name in ((bam_path, "x.bam"), (idx_src, "x.bam" + os.path.splitext(idx_src)[1])):
            dst = os.path.join(d, name)
            _io.s3().download_file(*_io.s3_split(src), dst)
            tmp.append(dst)
        bam_path, index_path = tmp
    try:
        bam = pysam.AlignmentFile(bam_path, index_filename=index_path)
        try:
            counts, depth, pcs, n_paired, n_r1 = _scan(bam, sites, overhang)
        finally:
            try:
                bam.close()
            except OSError:
                pass
    finally:
        for f in tmp:
            os.remove(f)
        if tmp:
            os.rmdir(os.path.dirname(tmp[0]))

    _write_percell(pcs, os.path.join(outdir, f"{sample}.igh_percell.tsv.gz"), sample)
    with gzip.open(os.path.join(outdir, f"{sample}.igh_depth.tsv.gz"), "wt") as o:
        o.write("sample\tgene\tpos\trel\tdepth_mapq255\tdepth_all\n")
        for g, s in sites.items():
            R0 = s["region"][0]
            for i, (du, da) in enumerate(zip(depth[g]["mapq255"], depth[g]["all"])):
                pos = R0 + i
                o.write(f"{sample}\t{g}\t{pos}\t{(s['donor'] - pos) if s['minus'] else (pos - s['donor'])}\t{du}\t{da}\n")
    rows = []
    for g, C in counts.items():
        for m in ("mapq255", "all"):
            for c in CLASSES:
                x = C[m][c]
                rows.append(f"{sample}\t{reference}\t{g}\t{m}\t{c}\t{x['reads']}\t{x['antisense']}\t{x['cb']}"
                            f"\t{x['cb_noUB']}\t{len(x['ub'])}\t{len(x['ur'])}\n")
    with open(os.path.join(outdir, f"{sample}.igh_counts.tsv"), "w") as o:
        o.write(COUNTS_HEADER + "".join(rows))

    _log(f"\n{sample} ({reference})  paired reads: {n_paired}; Read 1 skipped: {n_r1}\n"
         f"MAPQ 255, reads / UMIs(CB+UB)\ngene\t" + "\t".join(CLASSES[1:]), verbose)
    for g, C in counts.items():
        _log(g + "\t" + "\t".join(f"{C['mapq255'][c]['reads']}/{len(C['mapq255'][c]['ub'])}" for c in CLASSES[1:]),
             verbose)
    if plot:
        from .plotting import coverage_qc

        coverage_qc(sites, depth, counts, title=f"{sample} ({reference}): Read 2 coverage, IGH constant genes",
                    out=os.path.join(outdir, f"{sample}.igh_coverage.png"))
    return rows


def process(roots, gtf, outdir, genes=DEFAULT_GENES, bam_name="sample_alignments.bam", run_regex=None, keep=None,
            sample_map=None, overhang=8, tmpdir=None, plot=True, barcodes=True, verbose=True):
    """Find BAMs under `roots`, derive junction sites from `gtf`, and process every BAM into `outdir`.
    barcodes: also write {sample}.barcodes.tsv.gz from the run's Cell Ranger raw matrix and cell calls
    (needed for ambient correction; see splitends.ambient).

    Returns (manifest list, failed sample names). A failed BAM is logged and skipped.
    """
    os.makedirs(outdir, exist_ok=True)
    tmpdir = tmpdir or os.path.join(outdir, "_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    found = find_bams(roots, bam_name=bam_name, run_regex=run_regex, keep=keep, sample_map=sample_map, verbose=verbose)
    if not found:
        raise FileNotFoundError(f"no {bam_name} found under {roots}")
    with open(os.path.join(outdir, "manifest.tsv"), "w") as o:
        o.write("sample\trun\tper_sample_outs\treference\tbam\tindex\traw_h5\tcell_calls\n")
        for x in found:
            o.write(f"{x['sample']}\t{x['run']}\t{x['ps']}\t{x['reference']}\t{x['bam']}\t{x['index']}"
                    f"\t{x['raw_h5'] or 'NA'}\t{','.join(x['called']) or 'NA'}\n")
    _log(f"{len(found)} BAMs:\n" + "\n".join(f"  {x['sample']}\t{x['reference']}\t{x['bam']}" for x in found), verbose)

    sites = derive_sites(gtf, genes, verbose=verbose)
    if not sites:
        raise ValueError("no usable genes: none has a secreted/membrane transcript pair in the GTF")
    write_sites(sites, os.path.join(outdir, "igh_sites.tsv"))

    all_rows, failed = [], []
    for x in found:
        try:
            all_rows += process_bam(x["bam"], sites, outdir, x["sample"], index_path=x["index"],
                                    reference=x["reference"], overhang=overhang, plot=plot, tmpdir=tmpdir,
                                    verbose=verbose)
            if barcodes:
                from .ambient import write_barcode_table

                write_barcode_table(x, outdir, tmpdir=tmpdir, verbose=verbose)
        except Exception as e:  # keep going; report at the end
            _log(f"FAILED {x['sample']}: {type(e).__name__}: {e}", verbose)
            failed.append(x["sample"])
    with open(os.path.join(outdir, "all_samples.igh_counts.tsv"), "w") as o:
        o.write(COUNTS_HEADER + "".join(all_rows))
    _log(f"\ndone: {len(found) - len(failed)}/{len(found)} samples", verbose)
    return found, failed
