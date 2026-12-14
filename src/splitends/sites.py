"""Secreted / membrane junction sites for IGH constant genes, derived from a GTF.

For each gene the membrane transcript is the one reaching furthest 3'. The secreted transcript is one whose last exon
overlaps a membrane-transcript exon and runs on past its 3' end; that 3' end is the donor (last shared base).
Coordinates are 1-based inclusive (GTF convention).
"""
import gzip
import re
import sys
from collections import defaultdict

from . import _io

DEFAULT_GENES = ("IGHM", "IGHA1", "IGHA2", "IGHG1", "IGHG2", "IGHG3", "IGHG4", "IGHE")
SITES_HEADER = ("gene\tchrom\tstrand\tmem_tx\tsec_tx\tall_tx\tregion\tlast_shared_exon\tdonor_last_shared_base"
                "\tsec_only\tmem_exons\tmem_intron\tintron_past_pA\n")


def read_gtf_exons(gtf, genes):
    """Exons per (gene, transcript) and (chrom, strand) per gene, for the named genes only."""
    gtf = _io.local_copy(gtf)
    genes = set(genes)
    tx, ginfo = defaultdict(list), {}
    with (gzip.open if gtf.endswith(".gz") else open)(gtf, "rt") as f:
        for line in f:
            if 'gene_name "IGH' not in line:
                continue
            p = line.split("\t")
            if p[2] != "exon":
                continue
            g = re.search(r'gene_name "([^"]+)"', p[8]).group(1)
            if g in genes:
                t = re.search(r'transcript_id "([^"]+)"', p[8]).group(1)
                tx[g, t].append((int(p[3]), int(p[4])))
                ginfo[g] = (p[0], p[6])
    return tx, ginfo


def _derive(g, tx, ginfo):
    chrom, strand = ginfo[g]
    minus = strand == "-"
    k = (lambda x: -x) if minus else (lambda x: x)  # larger k = further 3'
    end3 = lambda e: e[0] if minus else e[1]
    end5 = lambda e: e[1] if minus else e[0]
    T = {t: sorted(ex, key=lambda e: k(end5(e))) for (gg, t), ex in tx.items() if gg == g}  # exons 5'->3'
    mt = max(T, key=lambda t: k(end3(T[t][-1])))  # membrane = transcript reaching furthest 3'
    M = T[mt]
    cands = []
    for st, S in T.items():
        if st == mt:
            continue
        last = S[-1]
        for i, x in enumerate(M[:-1]):
            if x[0] <= last[1] and last[0] <= x[1] and k(end3(last)) > k(end3(x)):
                d = end3(x)
                sec = (last[0], d - 1) if minus else (d + 1, last[1])
                cands.append((sec[1] - sec[0] + 1, st, i, d, sec))
    if not cands:
        return None
    _, st, i, d, sec = min(cands, key=lambda c: (c[0], c[1]))
    mem = M[i + 1:]
    m1 = mem[0]
    allx = M + T[st]
    return dict(
        gene=g, chrom=chrom, strand=strand, minus=minus, mem_tx=mt, sec_tx=st, all_tx=",".join(sorted(T)),
        mem_tx_exons=M, sec_tx_exons=T[st],
        region=(min(e[0] for e in allx), max(e[1] for e in allx)),
        shared_exons=M[: i + 1], last_shared_exon=M[i], donor=d, sec_only=sec, mem_exons=mem,
        mem_intron=(m1[1] + 1, d - 1) if minus else (d + 1, m1[0] - 1),
        intron_past_pA=(m1[1] + 1, sec[0] - 1) if minus else (sec[1] + 1, m1[0] - 1),
    )


def derive_sites(gtf, genes=DEFAULT_GENES, verbose=True):
    """Return {gene: site dict} for genes with a secreted/membrane transcript pair; others are skipped with a warning."""
    tx, ginfo = read_gtf_exons(gtf, genes)
    sites = {}
    for g in genes:
        if g not in ginfo:
            if verbose:
                print(f"WARNING {g}: not in GTF, skipped", file=sys.stderr)
            continue
        s = _derive(g, tx, ginfo)
        if s is None:
            if verbose:
                ts = sorted(t for gg, t in tx if gg == g)
                print(f"WARNING {g}: no secreted/membrane transcript pair in GTF ({','.join(ts)}), skipped", file=sys.stderr)
            continue
        sites[g] = s
    return sites


def write_sites(sites, path):
    iv = lambda x: f"{x[0]}-{x[1]}"
    with open(path, "w") as o:
        o.write(SITES_HEADER)
        for s in sites.values():
            o.write("\t".join(map(str, [
                s["gene"], s["chrom"], s["strand"], s["mem_tx"], s["sec_tx"], s["all_tx"], iv(s["region"]),
                iv(s["last_shared_exon"]), s["donor"], iv(s["sec_only"]), ",".join(map(iv, s["mem_exons"])),
                iv(s["mem_intron"]), iv(s["intron_past_pA"])])) + "\n")
