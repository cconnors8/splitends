# SplitEnd5′

Call **secreted vs membrane** immunoglobulin heavy-chain transcripts per cell from 10x Genomics 5′ gene-expression BAMs,
attach the calls to an AnnData, Seurat or SingleCellExperiment object, and plot them. Installs, imports and runs as `splitends`.

Membrane and secreted heavy chains are made from the same gene by alternative RNA processing [1]. The two forms share
every constant exon up to one point (the *divergence point*). After it, secreted transcripts read straight on into a
short tailpiece, while membrane transcripts splice to two membrane exons (M1, M2). Read 2 of 5′ data
sometimes reaches that point, and each molecule (cell barcode + UMI) that does is classified:

![SplitEnd5′ read classes](docs/splitends_scheme.svg)

*Schematic, not to scale. Top: the IGH constant gene and its two mRNA forms, which share every exon up to the
divergence point (dashed line); secreted transcripts continue into the tailpiece, membrane transcripts splice to M1
and M2. Bottom: one example Read 2 alignment for each class that `splitends process` assigns.*


| call | evidence |
|---|---|
| **strict secreted** | a read runs unbroken across the divergence point into the tailpiece, ≥ 8 nt aligned on each side |
| **strict membrane** | a read is spliced exactly from the divergence point to the start of M1, ≥ 8 nt on each side |
| `*_any` | strict, plus reads lying wholly inside the tailpiece / membrane exons (more molecules; can favor the form with more uniquely classifiable sequence, which differs between isotypes; not calibrated) |
| conflict | a molecule with both a secreted and a membrane read; counted only as a conflict |

The strict call is the main one: it applies the same minimum anchor (8 nt) on each side of the divergence point
for both forms. That is a consistent rule, not a demonstration of equal sensitivity: secreted molecules are called
from continuous reads and membrane molecules from spliced alignments, and the difference in detection has not been
calibrated (see Interpreting).

**Subclass pooling.** IgA1/IgA2 and IgG1–4 are highly similar around the junction, so the aligner can place reads of
one molecule at different subclass loci, or as multimappers. How often this happens depends on the data, reference
and aligner; `igh_counts.tsv` gives junction counts per subclass and MAPQ set (`mapq255` vs `all`) for each sample, so
users can inspect the pattern. The package therefore writes pooled `IGHA` and `IGHG` rows that combine subclasses by
molecule. In the merge, IgA and IgG cells get the pooled call and keep their subclass from the V(D)J
data. IgM needs no pooling.

**Not measured:** IgD. Its annotation has a single transcript, and its secreted form is made by a separate splice
rather than read-through.

## Install

```bash
pip install "splitends[all] @ git+https://github.com/cconnors8/splitends.git"
# or, from a clone:
git clone https://github.com/cconnors8/splitends.git && cd splitends && pip install -e ".[all]"
```

`pysam`, `numpy`, `pandas`, `matplotlib`, `scipy` and `h5py` are always installed. The extras add `boto3` (`[s3]`, for `s3://` paths)
and `anndata` + `scanpy` (`[sc]`, for the merge and the UMAP plots). `[all]` installs both.

To try everything on synthetic data (no BAMs needed):

```bash
python examples/quickstart.py      # writes splitends_demo/ with outputs and figures
```

## 1. Process BAMs (on AWS or any machine with the BAMs)

```bash
splitends process \
  --root s3://my-bucket/project/multi_runs \
  --gtf  s3://my-bucket/refs/refdata-gex-GRCh38-2020-A/genes.gtf \
  --keep samples.txt \
  --outdir splitends_out
```

- **`--root`** takes one or more folders (local or `s3://`). Each is searched recursively for
  `sample_alignments.bam` + `.bai` (cellranger multi layout). S3 BAMs are copied to `--tmpdir` one at a time and
  deleted after. `boto3` handles credentials, region and retries.
- **`--keep`** (optional) is a text file of sample names to process, one per line. BAMs that match none are skipped
  before download. Names are matched as in the merge (below), so the AnnData's sample column works directly:
  `pd.Series(adata.obs["sample"].unique()).to_csv("samples.txt", index=False, header=False)`.
  Add `--sample-map` if those names differ from the Cell Ranger sample names.
- **`--run-regex`** keeps only run folders (the first folder under a root) matching a regex. Use the `=` form when the
  pattern starts with `-`, e.g. `--run-regex='-v2$'`.
- **`--genes`** defaults to `IGHM,IGHA1,IGHA2,IGHG1,IGHG2,IGHG3,IGHG4,IGHE`. Use one GTF for every sample, from the
  same genome assembly as all the BAMs (e.g. GRCh38 for `refdata-gex-GRCh38-*`). The junction positions are genomic,
  so 2020-A and 2024-A give the same sites, but a GTF from another assembly gives wrong ones. The GTF is not checked
  against the BAMs: the reference each BAM was aligned with is recorded in `manifest.tsv` (from the run's
  `outs/config.csv`), so check it there.

Outputs in `--outdir`:

| file | content |
|---|---|
| `igh_sites.tsv` | junction positions per gene (1-based, from the GTF) |
| `manifest.tsv` | sample, run, BAM, index, GEX reference, Cell Ranger raw matrix and cell-call files used |
| `{sample}.igh_percell.tsv.gz` | per barcode × gene × MAPQ set: molecules per call, **all barcodes incl. empty droplets** |
| `{sample}.igh_counts.tsv` | library-level reads / UMIs per region class (QC) |
| `{sample}.igh_depth.tsv.gz` | per-base Read 2 depth (QC, read-scheme figures) |
| `{sample}.igh_coverage.png` | per-sample coverage QC |
| `{sample}.barcodes.tsv.gz` | every barcode's total UMIs and Cell Ranger cell call, from the run's `raw_feature_bc_matrix.h5` and `sample_filtered_barcodes.csv` (for ambient correction) |
| `all_samples.igh_counts.tsv` | all `igh_counts` together |

Sample name = run folder name (or `run__sample` when a multi run holds several samples).

## 2. Merge into your object

The merge reads cell metadata from an AnnData (`.h5ad`), or from a Seurat or SingleCellExperiment object saved with
`saveRDS` (`.rds`). The format is taken from the file ending; `--fmt seurat` or `--fmt sce` also checks that the `.rds`
holds that class. Reading and writing `.rds` runs `Rscript`, so R must be on `PATH` with SeuratObject (for Seurat) or
SingleCellExperiment (for SCE) installed. Cell names are the object's `colnames`; its metadata (`meta.data` or
`colData`) plays the role of `obs` below.

```bash
splitends merge --obj my_object.h5ad --percell-dir splitends_out other_run_out --sample-key sample --outdir splitends_merge
splitends merge --obj my_seurat.rds  --percell-dir splitends_out --outdir splitends_merge --out my_seurat_igh.rds --ambient
```

- **`--out`** writes a copy of the object with the `igh_*` columns added, in the same format (a Seurat object gets them
  in `meta.data`, an SCE in `colData`). The input file is not changed.
- **`--ambient`** also runs the ambient correction (section 4) and adds its columns, so R users get them without Python.
- In R, without `--out`: `obj <- SeuratObject::AddMetaData(obj, read.delim("splitends_merge/igh_obs.tsv.gz", row.names = 1))`.

or in Python:

```python
import splitends
igh, report = splitends.merge.merge(adata, ["splitends_out", "other_run_out"], sample_key="sample",
                                    outdir="splitends_merge")  # also fills adata.obs
# later, from the file only:
splitends.merge.attach(adata, splitends.merge.read_igh("splitends_merge/igh_obs.tsv.gz"))
# a Seurat / SCE object: merge reads it, out= writes the annotated copy
igh, report = splitends.merge.merge("my_sce.rds", ["splitends_out"], out="my_sce_igh.rds")
```

**Matching.** Each cell is identified by its library and its 16-nt cell barcode. Nothing is assumed about how
`obs_names` are built.

- **Library:** the obs column `sample_key` (default `"sample"`). Its values are matched to the Cell Ranger sample
  names (the `sample` column of `manifest.tsv`): exactly, or else ignoring case and the separators `-` `_` `.` and
  spaces. Pass `sample_key=None` for an object with a single library.
- **Different names:** if your names differ from Cell Ranger's, give `sample_map`. It takes a dict
  `{cellranger_name: obs_name}`, a two-column file of the same, or a function. Names it does not cover are used
  as they are.

  ```python
  merge.merge(adata, dirs, sample_map={"run_0423_S1": "donor1_B_d14"})
  merge.merge(adata, dirs, sample_map=lambda s: s.rsplit("-", 1)[0])   # e.g. drop a trailing batch tag
  ```
- **Barcode:** found in `obs_names` with `barcode_regex` (default `([ACGT]{16})`). This covers `AAAC…-1`,
  `AAAC…-1-3` (scanpy `concat`), `sample_AAAC…` and similar. If the barcode is only in a column, pass `barcode_key`.
  The `-1` GEM-well suffix is ignored on both sides.
- **Checks:** the match report (`igh_match_report.tsv`, also printed) lists each Cell Ranger sample with the obs sample
  it matched, how many of its barcodes are cells in the object, and every sample on either side that found no
  partner. The merge stops if two Cell Ranger samples match the same obs sample, or two cells share a library and
  barcode. It warns when a sample matched by name but none of its barcodes did, which points to the barcode settings.

Columns added to `obs` (values on the cell's own isotype; NaN = sample not processed):

| column | meaning |
|---|---|
| `igh_gene` | own isotype from `vdj_col` (default `c_call_VDJ_main`; `IGHM`, `IGHA`, `IGHG`, `IGHE`; subclass stays in the V(D)J column) |
| `igh_library` | the Cell Ranger sample the cell was matched to (used by the ambient correction) |
| `igh_sec_strict`, `igh_mem_strict`, `igh_conflict_strict` | strict molecule counts |
| `igh_sec_any`, `igh_mem_any`, `igh_conflict_any` | looser call |
| `igh_mem_frac_strict` / `_any`, `igh_sec_frac_strict` / `_any` | per-cell fractions |
| `igh_informative` | ≥ 1 strict junction molecule |
| `igh_umis`, `igh_intron_umis`, `igh_raw_umi_only` | all molecules on the gene; unspliced intron (pre-mRNA); molecules without a corrected UMI |
| `igh_mismatch_sec_strict`, `igh_mismatch_mem_strict`, `igh_mismatch_genes` | strict junction molecules on genes other than the cell's own isotype (e.g. `IGHA:3/0` = 3 secreted, 0 membrane) |

## 3. Tables and plots

```python
from splitends import tables, pl

tables.fraction_table(adata, by=["cell_type", "day"])                # pooled + per-cell median, Wilson 95% CI
tables.fraction_table(adata, by="cell_type", group_key="c_call_VDJ_main",
                      groups=["IGHA1", "IGHA2", "IGHG1", "IGHG2", "IGHG3", "IGHG4"])  # by subclass

pl.umap_fraction(adata, mode="cell", fraction="both")                # per cell; membrane and secreted rows
pl.umap_fraction(adata, mode="cluster", cluster_key="leiden", cmap="magma")    # pooled per cluster
pl.umap_fraction(adata, group_key="c_call_VDJ_main", groups=["IGHA1", "IGHA2", "IGHG1"], mode="cluster", ncols=3)

pl.violin_fraction(adata, groupby="leiden", order=["2", "0", "4", "1"],
                   labels={"2": "naive", "0": "memory", "4": "activated", "1": "ASC"}, min_reads=3)

fig, tab = pl.trajectory(adata, x="day", hue="donor", mask=adata.obs.cell_type == "B",
                         palette={"donor1": "#1b9e77", "donor2": "#d95f02"}, x_ticks={14: "d14", 45: "d45", 100: "d100"})

pl.read_scheme(["splitends_out"], "genes.gtf", gene="IGHM",
               groups={"ASC": "_ASC_", "B cell": "_B_"}, overlay=True, out="figs/IGHM_overlay")
```

Every plot function returns the Figure; `out="path.png"` saves it (a path without an extension writes `.png` and
`.pdf`). Common options:

- **Groups:** `groups` / `group_key` choose the isotypes (`igh_gene`) or subclasses (`c_call_VDJ_main`).
- **Strict or loose:** `level="strict"` or `"any"`.
- **Your own counts:** `sec_col` / `mem_col` take substitute count columns, e.g. ambient-corrected ones.
- **Cell subset:** `mask` restricts cells.
- **Colors:** `cmap`, `palette`, `line_colors`, `form_colors`, `violin_color`, `point_color`.
- **Layout:** `ncols`, `panel_size`, `figsize`.
- **UMAP plots:** these use scanpy's `sc.pl.embedding`, with the gray background of all cells first and then the
  selected cells; `basis` picks the embedding.

`read_scheme`:

- **Genes:** `gene="IGHG"` / `"IGHA"` pools subclasses, lined up against IGHG1 / IGHA1 at landmarks (last shared exon,
  divergence point, tailpiece end, membrane exon boundaries).
- **Groups and splits:** `groups` are `{name: regex on sample name}`. `split` divides each group by a label per
  sample: a regex whose captured groups form the label (`split=r"_(d\d+)$"` gives `d14`, `d45`, …), a dict
  `{sample: label}`, or a function. Labels sort naturally (d14 before d100).
- **Overlay:** `overlay=True` draws one line per group, scaled to that group's depth just before the divergence point.
- **Counts:** they are library-level, so they include empty droplets. Per-cell numbers come from the merge.

The same figure from the command line: `splitends scheme --indir splitends_out --gtf genes.gtf --gene IGHM --group ASC='_ASC_' --group B='_B_' --overlay`.

## 4. Ambient RNA correction

Plasma cells express abundant secreted-form IGH mRNA, and cell-free RNA in the suspension (e.g. from lysed cells) can
enter any droplet [2]. In a B cell with few IGH molecules of its own, ambient molecules of the same isotype are
indistinguishable from its own and shift its fraction toward the ambient composition (`amb_mem_frac` in the
estimate table; when ambient IGH is mostly secreted-form, membrane fractions read low).
The ambient amount is measured from candidate empty droplets, defined by Cell Ranger rather than by your AnnData:

- **Candidate empty droplet:** a barcode that Cell Ranger did *not* call as a cell (in any sample of the run) and that
  has total Gene Expression UMIs inside `umi_range` (default 10–100). This is an operational definition, not a
  guarantee: cells with little RNA can have counts in the same range as empty droplets [3], and any such cell left
  uncalled adds its own IGH molecules to the estimate. Narrow `umi_range` if that is a concern. Totals come from `raw_feature_bc_matrix.h5`
  (`multi/count/` in Cell Ranger 7–9, top of `outs/` in 10), and cell calls from every
  `sample_filtered_barcodes.csv` under `per_sample_outs/`. Cells removed from your object after Cell Ranger (QC,
  V(D)J filtering) are therefore never mistaken for soup.
- **Ambient per droplet**, per library and isotype: strict secreted and membrane junction molecules in those
  candidate empty droplets ÷ their number. Droplets with no IGH read count in the denominator, so this is an average:
  individual droplets receive varying amounts, often none. No cell-type annotations or detector cells are
  required; the estimate is sample-specific and reflects the ambient RNA measured in that library. The correction
  has only been tested on synthetic data.

`process` writes the barcode tables automatically. For runs processed before this existed, write them into the same
folder without touching the BAMs:

```bash
splitends barcodes --root s3://my-bucket/project/multi_runs --keep samples.txt --outdir splitends_out
```

```python
from splitends import ambient, tables, pl

amb = ambient.estimate(["splitends_out"])                     # per library x isotype: n_empty, amb_sec, amb_mem
ambient.correct(adata, amb)                                # adds igh_amb_* and *_ac columns

tables.fraction_table(adata, by="cell_type", ambient=True)     # mem_frac next to mem_frac_raw
pl.umap_fraction(adata, mode="cluster", ambient=True)
pl.trajectory(adata, x="day", hue="donor", mask=is_B, ambient=True)
```

- **Columns added:** `igh_amb_sec`, `igh_amb_mem` (expected ambient molecules for the cell's library and own isotype);
  `igh_sec_strict_ac`, `igh_mem_strict_ac` (counts minus ambient, clipped at 0); `igh_mem_frac_strict_ac`.
- **Pooled values** (`ambient=True` in tables and plots) subtract the summed ambient from summed counts, then clip
  each group's corrected secreted and membrane totals at 0. This avoids clipping cell by cell, but the clip can still
  bias a group with few molecules of one form upward. Per-cell values are clipped at 0, which biases single cells
  slightly upward.
- **Assumption:** cell droplets receive the same ambient as empty droplets.
- **Scope:** strict calls only. Cells from libraries without an estimate get NaN and are dropped when `ambient=True`.

## Interpreting

- **Pooled vs per-cell.** Pooled fractions sum molecules, and an ASC typically carries far more IGH mRNA than a B
  cell. A few plasmablast-like cells in a B-cell gate can therefore dominate a subset's pooled number. Report the
  per-cell median (from `fraction_table`) or split by cluster as well.
- **Intervals.** Wilson intervals treat molecules as independent, so they are too narrow when cells or libraries vary.
  With `ambient=True` they are computed on corrected counts (rounded) and do not include uncertainty in the ambient
  estimate. Treat them as descriptive. The package does no hypothesis testing; compare groups at the level of donors or
  libraries.
- **Ambient RNA.** Ambient IGH shifts low-count cells toward the ambient composition, which `ambient.estimate`
  reports per library. Report raw and ambient-corrected values side by side (section 4).
- **Pre-mRNA.** Unspliced pre-mRNA can add a little to the strict secreted counts; `igh_intron_umis` shows how much.
- **Unequal sensitivity.** The two forms are detected by different read types (continuous vs spliced) on transcripts
  of different length and 3′ end, and the relative detection rate has not been measured. Compare samples and clusters
  rather than reading absolute fractions.

## Tests

```bash
pip install -e ".[test]" && pytest
```

The tests run the full pipeline on `splitends.datasets.synthetic`. Tests of `.rds` objects build Seurat and SCE
objects from the synthetic AnnData and are skipped when Rscript or the R package is missing. The synthetic data has multi-style run folders with
Cell Ranger matrices and cell calls, Poisson ambient soup per droplet, empty droplets, and called B cells that are
missing from the AnnData. The tests check that the code does what is described here, on data generated under these
same assumptions (membrane probabilities, soup composition, IgA misplacement); they are not validation of accuracy on
real data. They check:

- merging into Seurat and SCE `.rds` objects gives the same calls as the AnnData, and `--out` / `--ambient` write
  them back into the object;
- the merge gives identical calls for different obs layouts (scanpy-concat names, `sample_barcode` names, barcode in
  a column, renamed samples with a dict or function `sample_map`, case and separator differences, a single library),
  and reports or rejects unmatched and ambiguous samples;
- ambient-corrected strict fractions recover the simulated truth (including IgA, with half of IgA1's membrane
  molecules placed at IGHA2), while raw ones read low;
- filtered-out cells stay out of the soup, and the soup's composition matches the simulation;
- the exact call for each read type (duplicates, short anchors, Read 1, MAPQ, conflicts);
- the IGHA1 junction positions from GRCh38;
- every plot and CLI command.

## References

1. Janeway CA Jr, Travers P, Walport M, Shlomchik MJ. *Immunobiology: The Immune System in Health and Disease*, 5th ed.
   Garland Science; 2001. Section "Structural variation in immunoglobulin constant regions".
   https://www.ncbi.nlm.nih.gov/books/NBK27106/
2. Young MD, Behjati S. SoupX removes ambient RNA contamination from droplet-based single-cell RNA sequencing data.
   *GigaScience* 2020;9:giaa151. https://doi.org/10.1093/gigascience/giaa151
3. Lun ATL, Riesenfeld S, Andrews T, Dao TP, Gomes T, Marioni JC. EmptyDrops: distinguishing cells from empty droplets
   in droplet-based single-cell RNA sequencing data. *Genome Biology* 2019;20:63.
   https://doi.org/10.1186/s13059-019-1662-y
