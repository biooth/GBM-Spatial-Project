# GBM-Spatial-Project

**Pilot update - 21 December 2026.** A context-only spatial prediction experiment was successfully run on real GBM-Space Visium data. The single-nucleus classification / gene-importance pipeline is implemented and smoke-tested, but **atlas classification accuracy, gene SHAP ranks and nucleus-level expression summaries are pending**: the 11.27 GB compressed single-nucleus archive contains a 62.41 GB H5AD, and extraction was not complete in the initial 20-minute session. No synthetic metrics are reported as biological results.

## 1. Research question and variables

The [GBM-Space atlas](https://www.gbmspace.org/) reports 1,025,329 nuclei, 12 glioblastomas, 71 microenvironmental cell types plus 28 malignant states (99 annotated clusters), and approximately 300,000 spatial transcriptomes spanning 97 Visium sections.

| Task | Independent variables | Dependent variable |
|---|---|---|
| Nucleus classification | Normalized expression for each gene in a nucleus (selected using training-only variance); no embedding, patient ID or annotation features | Atlas-annotated cell type or malignant state (categorical); start with broad cell type, then fine state |
| Spatial signature regression | Non-target raw gene counts from adjacent Visium tissue spots, normalized/log-transformed and aggregated; graph topology | Continuous three-gene guanine-nucleotide biosynthesis transcript signature at focal spot |

A **Visium spot is not a single cell**. Each may contain mixtures of tumor, immune and other cells. The transcript signature is a proxy for expression of a subset of the biosynthetic pathway, not an assay of GTP concentration, metabolic flux, protein activity, or clinical outcome.

## 2. Preliminary nucleus classification (code ready; actual results pending)

`classification.py` inspects H5AD data then samples up to 1,500 nuclei per patient in randomly selected short blocks (seed 42). The patient-level train/validation/test split avoids training on nuclei from a held-out tumor. The actual annotation and donor columns and expression matrix must be verified from the extracted data before running; specify the donor/tumor ID, never a sampling-site ID.

The pilot fits regularized multiclass logistic classification via SGD with log loss (one-vs-rest), an efficient linear model for sparse expression. Reports:
- Majority-class baseline, accuracy, balanced accuracy, macro-F1, weighted-F1 and a full per-class report, including unseen test labels and per-patient accuracy.
- Up to 1,000 most variable training genes, forcing IMPDH1, IMPDH2 and GMPS into the candidate set even if absent from the top-variance list.
- Linear interventional SHAP at the decision-score/logit level: phi(i,j,c) = beta(c,j) * (x(i,j) - mean_train(j)). The mean absolute attribution over validation cells and classes ranks genes; negative signed SHAP values are **not** automatically unimportant.
- Compare the full logistic model with top-100 validation SHAP features, removal of all three pathway genes, and a three-gene-only model. All performance comparisons use the same held-out test nuclei; rank selection uses validation, not test.
- Per-label sample size, patient count, mean expression, equal-patient-weighted mean expression and fraction detected for each pathway gene. These will identify which annotated types/states express the genes most in the pilot sample.

| Result | Status |
|---|---|
| Actual nucleus classification accuracy / F1 | Pending full H5AD extraction and metadata verification |
| IMPDH1 / IMPDH2 / GMPS global SHAP rank | Pending (rank within candidate features, not genome-wide) |
| Cell types/malignant states with highest actual single-nucleus expression | Pending |
| Code execution | Passed a synthetic H5AD smoke test; non-biological results intentionally omitted |

Atlas labels were derived in part from transcriptional measurements, meaning a model predicting them is reproducing existing annotations, not independently proving cell identity. SHAP measures predictive contribution, not causal significance or enzyme function.

### How to inspect and run on Windows

1. Download the two datasets from the GBM-Space homepage. Extract to a location with substantial free disk space (the snRNA H5AD alone expands to ~62.4 GB). The Visium archive contains individual H5ADs under `anndata/` and its own README.
2. Install or activate an environment with Python, NumPy, SciPy, pandas, scikit-learn, h5py (see `requirements.txt`). The code reads selected HDF5 rows rather than loading the entire atlas or histology images into memory.
3. From the repository folder:

```powershell
python classification.py "PATH\GBM_space_snRNA.h5ad" --inspect
```

4. Use the verified **cell-type/state metadata column**, **patient/tumor metadata column**, gene-symbol index/column, and data format indicated by the archive README. Replace the placeholders below, choose `--expression raw` if using raw counts, or `--expression log` for already log-normalized expression. If using a raw layer, choose `--matrix raw/X` or `--matrix layers/<layer>`; use `--gene-column <column>` if the variable index contains IDs rather than gene names.

```powershell
python classification.py "PATH\GBM_space_snRNA.h5ad" --label "<label column>" --patient "<patient column>" --expression log --out results/classification
```

The script writes `metrics.json`, `classification_report.csv`, `gene_importance.csv`, and `expression_by_label.csv`. Run separately for broad and fine annotations if both exist. Review the outputs and report actual metrics here before making biological claims.

## 3. Spatial graph feasibility and completed pilot

### Graph construction

- **Nodes:** in-tissue Visium spots from a section. The archive provides `obs/array_row`, `obs/array_col`, and `obsm/spatial` (image coordinates). 
- **Edges:** each spot connects to its six possible immediate hexagonal-grid neighbors (offsets (0,+/-2), (+/-1,+/-1)). Edges are within a section only; there are no cross-patient edges or self loops. Isolated or zero-library-size spots are excluded from regression scoring.
- **Node features:** only columns with `var/feature_types == "Gene Expression"` are considered; inferred cell-state/niche abundances and histopathology features are excluded to avoid indirect target leakage. Ambiguous duplicate gene symbols are discarded. The three target genes are excluded everywhere, including **neighboring** nodes. The pilot selects 256 non-target genes by variance on the training sections only.
- **Target:** for spot i, y(i) = mean over g in {IMPDH1, IMPDH2, GMPS} of log1p(10,000 * count(i,g) / max(1, non-target gene library size(i))). Inputs are normalized using the non-target library size as well, so target measurements are not in the input denominator.
- **Model:** one-hop mean message passing constructs m(i) = mean(x(j), j adjacent to i). Ridge regression on m(i) is the transparent baseline. A compact neural graph regressor applies a trainable 32-unit hidden layer to this fixed aggregate (GraphSAGE-like mean aggregation without a focal self-feature). This is a single-hop fixed-message-passing proof of concept, **not** a fully developed multi-layer GraphSAGE/GAT.

### Data used

11 tissue sections, one from each of 11 patients; exact filenames in `spatial_sections.txt`. The AT15 donor's inspected reduced-panel sections lack IMPDH1, so they were excluded; a missing gene is not an observed zero. This pilot is a small subset of the entire atlas, not the full 97 sections.

- Training: 8 patients (AT11, AT12, AT13, AT14, AT3, AT6, AT7, AT9); **20,624** spots.
- Test: 3 completely held-out patients (AT10, AT4, AT5); **6,549** spots.
- Patient split seed: 42. Feature selection and standardization fit on training data only. Hyperparameters were fixed for this pilot, with no test-set tuning.

### Real held-out spatial results

| Model | MAE (lower) | RMSE (lower) | R� (higher) | Pearson r |
|---|---:|---:|---:|---:|
| Training-mean predictor | 0.2039 | 0.2487 | -0.0494 | N/A |
| **True-neighbor ridge regression** | **0.1750** | **0.2229** | **0.1573** | **0.3974** |
| Self-only non-target expression ridge (comparator) | 0.1757 | 0.2277 | 0.1205 | 0.3608 |
| Shuffled-neighbor ridge (spatial control) | 0.2070 | 0.2567 | -0.1175 | -0.0035 |
| Neural mean-message-passing regressor | 0.2533 | 0.3108 | -0.6378 | 0.3390 |

The true-neighbor ridge model reduced MAE by ~14.2% and RMSE by ~10.4% relative to the training-mean baseline. The shuffled control lost the correlation seen in true neighborhoods, suggesting spatial structure is informative in this split. The context-only ridge also slightly outperformed the focal non-target expression baseline overall. The pooled R� is modest; within-patient ridge R� values are 0.062 (AT10), 0.059 (AT4) and 0.056 (AT5), so pooled performance should not be interpreted as strong within-tumor prediction.

The neural model did not converge within 35 iterations and performed substantially worse than ridge; **there is no evidence yet of a neural-model advantage**. More hyperparameter development must use separate patient-level validation, not the three test patients in this table. Because only three patients were held out and spots are spatially correlated, these are exploratory rather than definitive performance estimates.

See [results/spatial.json](results/spatial.json) for unrounded metrics and per-test-patient evaluation.

### Exploratory composition associations (Visium, not cell-specific expression)

For each selected section, we calculated Spearman correlation between log-normalized gene abundance in tissue spots and each inferred cell-state abundance fraction. The summary is the median of section/patient correlations, restricted here to states supported by at least three patients. Positive association means spots with higher estimated state fraction tend to show more of the gene; it does **not** show the gene originates from that cell type. Cell-state estimates are expression-derived and potentially circular.

| Gene | Top positively associated state labels in this pilot | Median Spearman rho | Patients |
|---|---|---:|---:|
| IMPDH2 | Undefined 5 | 0.185 | 6 |
| IMPDH2 | Undefined 4 | 0.117 | 9 |
| IMPDH2 | OPC-neuronal-like | 0.116 | 10 |
| IMPDH2 | Plasma cells | 0.115 | 6 |
| IMPDH2 | HSP-response T cells | 0.105 | 11 |
| GMPS | Inh SST (Chodl) | 0.116 | 8 |
| GMPS | Exc L5 ET | 0.102 | 9 |
| GMPS | Proliferative T cells | 0.099 | 11 |
| GMPS | Inh PAX6 | 0.094 | 9 |
| GMPS | NPC-neuronal-like 4 | 0.086 | 11 |
| IMPDH1 | Proliferative T cells | 0.120 | 11 |
| IMPDH1 | NPC-neuronal-like 1 | 0.113 | 11 |

These positive correlations are weak. They motivate (but do not replace) actual single-nucleus expression summaries. The full descriptive output is in [results/spatial_state_associations.csv](results/spatial_state_associations.csv).

### Reproduce spatial experiments

```powershell
python spatial_pilot.py "PATH\spatial_data_visium\anndata" --section-list spatial_sections.txt --out results/spatial.json
python spatial_state_associations.py "PATH\spatial_data_visium\anndata" --section-list spatial_sections.txt --out results/spatial_state_associations.csv
python smoke_test.py
```

## 4. Next research steps

1. Complete the nucleus classification with verified metadata, then compare pathway-gene expression across both broad types and fine malignant states and report all three SHAP ranks.
2. Expand Visium to multiple sections per patient; hold out patients, not spots or slides. Use nested patient-level validation to optimize a GraphSAGE/GAT model and compare with the strong ridge baseline. Quantify uncertainty at the patient level (not independent-spot bootstrap).
3. Explore distance-weighted edges, histological covariates and cell-state abundance only as clearly delineated additional experiments; remove possible target-derived features and evaluate context-only vs focal-only vs combined models. Perform repeated spatial shuffles.
4. Test additional independent GBM data; investigate whether the transcript signature predicts biochemical GTP biosynthesis using orthogonal measurements. This pilot does not establish a causal microenvironmental mechanism or therapy response.

## References / tutorials

- [GBM-Space atlas and data downloads](https://www.gbmspace.org/) and [CELLxGENE Explorer](https://www.gbmspace.org/cellxgene/).
- De Jong et al., *A spatiotemporal cancer cell trajectory underlies glioblastoma heterogeneity*, [Nature](https://doi.org/10.1038/s41586-026-11234-8). Data providers' Visium archive README documents gene feature types, spatial grid and deconvolution.
- [CELLxGENE hosted tutorials](https://cellxgene.cziscience.com/docs/04__Analyze%20Public%20Data/4_1__Hosted%20Tutorials): use left metadata panel for annotations and patient filters, center UMAP, right panel for IMPDH1/2 and GMPS visualization. The Explorer is suitable for exploratory views; use the H5AD for reproducible quantitative modeling.
- [Graph neural networks: A gentle introduction](https://www.youtube.com/watch?v=xFMhLp52qKI) (recommended video; not watched end-to-end in this pilot).
- [SHAP introduction](https://www.geeksforgeeks.org/machine-learning/leveraging-shap-values-for-model-insights-and-enhanced-performance/). For this particular linear classifier, the exact interventional score-space formula avoids the need for a separate SHAP package.
