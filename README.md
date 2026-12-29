# GBM-Spatial-Project

## December 28, 2026 · Graph neural network and replication

[Start here](spatial_models/START_HERE.md) · [Model code](spatial_models/graph_model.py) · [Compare runs](spatial_models/summary/models.csv) · [Patient results](spatial_models/summary/patients.csv) · [Trained models and predictions](spatial_models/graph/)

Across 27,173 tissue spots from 11 patients, adding immediate neighbors to a model of the IMPDH1, IMPDH2 and GMPS RNA score changed mean held-out patient R² by +0.0030, −0.0007 and −0.0012 across three initializations. The graph showed no consistent advantage over focal measurements alone. The [reproduction package](spatial_models/) also includes the classification rerun and [gene rank comparisons](spatial_models/summary/rank_stability.csv).

## December 25, 2026 · Malignant cell states and spatial prediction

[Read the report](analysis/GBM_Findings.pdf) · [Browse the results](analysis/results/) · [Reproduce the analysis](analysis/README.md)

- **Malignant cell states.** Among 11,413 malignant nuclei, classification accuracy was 64.81% for nine broad states and 59.90% for 28 fine states on the original patient split. The original optimizer reached its iteration limit. In a separate leave-one-patient-out analysis with a converged solver, GMPS showed the largest median improvement in broad SHAP rank among the three pathway genes.
- **Within tumors.** Proliferative malignant nuclei had higher mean GMPS expression than the other malignant nuclei in 11 of 12 patients. Hypoxic malignant nuclei had higher mean IMPDH2 expression in 9 of 12. These exploratory RNA associations require independent validation.
- **Spatial prediction.** Across 11 held-out patients, adding neighboring expression increased mean within-patient R² from 0.0249 to 0.0265 after adjustment for sequencing depth and estimated cell composition. Only 5 of 11 patients improved. The pooled pilot below used a different evaluation and does not establish a consistent spatial benefit.

## Dec-21

**Pilot update - 21 December 2026.** Completed real-data cell-type/state classification, exact linear score-space SHAP analysis, three-gene ablation and sampled gene-expression summaries on 18,000 GBM-Space nuclei from all 12 donors. Also completed a context-only Visium spatial prediction pilot on 27,173 spots from 11 donors. Both experiments use patient-held-out test data. These are exploratory pilots, not final atlas-wide or clinical validation results.

### Why predict guanine nucleotide biosynthesis gene expression from nearby tissue?

**Research question.** Can gene expression in neighboring tissue help predict the average expression of *IMPDH1*, *IMPDH2* and *GMPS* at a glioblastoma (GBM) tissue spot, beyond what we can predict from that spot's other genes and cell composition?

[Experimental work in GBM models](https://www.nature.com/articles/s41467-020-17512-x) links GTP synthesis to DNA repair and radiation resistance. A [study of the response to radiation](https://pubmed.ncbi.nlm.nih.gov/41292630/) also found that IMPDH1 moved into the nucleus after irradiation. Mapping where the three-gene RNA signature is high could help prioritize regions for follow-up measurements of enzyme activity, GTP production and radiation response. The RNA signature alone measures none of these outcomes.

**What the pilot found.** Across three held-out patients, ridge regression using neighboring spots achieved a pooled R² of 0.157, compared with 0.120 using the focal spot alone and −0.118 after shuffling neighbors within sections. All three models excluded the target genes from their inputs. [Within individual patients](results/spatial.json), the neighbor model explained only 5.6–6.2% of the variation. Nearby spots may share similar cell populations. The pilot cannot establish that neighboring cells regulate the pathway or that the performance difference is statistically significant.

**How to test the hypothesis**

1. Compare a focal-only model with one that adds neighboring expression. Repeat the comparison with different patients held out, using identical splits for both models.
2. Account for cell composition, proliferation, hypoxia and sequencing depth in both models.
3. Identify which neighboring genes and cell populations predict higher scores, including whether high-scoring regions cluster near specific immune populations.
4. Test whether prediction improves more with immediate neighbors than with distant spots or repeatedly shuffled neighborhoods.

## 1. Research question and variables

The [GBM-Space atlas](https://www.gbmspace.org/) reports 1,025,329 nuclei, 12 glioblastomas, 71 microenvironmental cell types plus 28 malignant states (99 annotated clusters), and approximately 300,000 spatial transcriptomes spanning 97 Visium sections.

| Task | Independent variables | Dependent variable |
|---|---|---|
| Nucleus classification | Normalized expression for each gene in a nucleus (selected using training-only variance); no embedding, patient ID or annotation features | Atlas-annotated cell type or malignant state (categorical); start with broad cell type, then fine state |
| Spatial signature regression | Non-target raw gene counts from adjacent Visium tissue spots, normalized/log-transformed and aggregated; graph topology | Continuous three-gene guanine-nucleotide biosynthesis transcript signature at focal spot |

A **Visium spot is not a single cell**. Each may contain mixtures of tumor, immune and other cells. The transcript signature is a proxy for expression of a subset of the biosynthetic pathway, not an assay of GTP concentration, metabolic flux, protein activity, or clinical outcome.

## 2. Completed nucleus classification and guanine-gene analysis

### Data and methodology

The actual H5AD was extracted and inspected. Source matrix `X` contains 1,025,329 nuclei x 36,601 genes in CSR format; its values are raw transcript counts. The archive README and metadata verified `donor_id` (12 tumors), `annotation_coarse` (18 broad classes covering malignant and TME populations), `annotation_granular` (99 fine malignant/TME states), `cell_status` (Malignant or TME), and `var/SYMBOL` (HGNC symbols). The 18,000-nucleus pilot sampled 1,500 nuclei per tumor using randomly selected short runs (seed 42); this is a patient-balanced sample, not a representative sample of atlas-wide cell-type prevalence.

- Train: **12,000 nuclei** from AT15, AT4, AT10, AT11, AT9, AT12, AT7, AT5.
- Validation: **3,000 nuclei** from AT14, AT3.
- Test: **3,000 nuclei** from AT6, AT13. No test-patient nuclei were used for fitting, variable-gene selection, standardization, or feature ranking.
- Normalize raw counts to counts per 10,000 within each nucleus, then log1p transform.
- Choose 1,000 most variable genes from training alone, force IMPDH1, IMPDH2 and GMPS into the candidate set (1,003 total), and fit non-centering standardization on the training sample.
- Train a regularized one-vs-rest logistic classifier using stochastic gradient descent with log loss. Use the same sampled cells, features, and donor split for both annotation levels. Fixed hyperparameters: alpha = 0.0001, L2 penalty, 100 iterations maximum.
- Fine labels were sampled for 97 of the 99 atlas classes. Training included 93 fine labels and test included 78; 14 test nuclei from four fine classes were not represented in training and were counted as classification errors. Broad annotations included all 18 labels in train and test.

### Actual held-out test classification metrics

| Model | Broad accuracy | Broad balanced accuracy | Broad macro-F1 | Fine accuracy | Fine balanced accuracy | Fine macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Training majority class | 21.90% | 5.56% | 0.0200 | 0.20% | 1.28% | 0.0001 |
| **Full logistic (1,003 genes)** | **78.40%** | **59.89%** | **0.6263** | **61.60%** | **34.54%** | **0.3074** |
| Validation SHAP top 100 genes | 77.23% | 54.66% | 0.5413 | 55.43% | 22.57% | 0.2064 |
| Remove IMPDH1/IMPDH2/GMPS | 78.83% | 60.62% | 0.6293 | 60.73% | 34.19% | 0.3009 |
| Only IMPDH1/IMPDH2/GMPS | 19.87% | 7.58% | 0.0282 | 0.93% | 1.39% | 0.0016 |

Full-model weighted F1 was 0.7855 (broad) and 0.6079 (fine). Test accuracy differed between patients: AT6 65.67% and AT13 91.13% for broad; AT6 55.73% and AT13 67.47% for fine. The fine-class majority baseline is exceptionally low because the most common training state is rare in the held-out patients; the full-model micro/macro discrepancy reflects uneven performance across states. These metrics do not represent performance across all patients; only two donors were held out. Full, reduced and ablated models sometimes hit the 100-iteration cap before convergence; model comparisons are preliminary and not evidence of a statistically significant difference.

### Gene importance: exact linear interventional SHAP

For the linear decision score of class c, feature j's attribution is phi(i,j,c) = beta(c,j) x (x(i,j) - mean_train(j)). Ranking uses mean absolute attribution over validation nuclei and class scores. This is exact **score-space SHAP for the interventional linear-feature formulation**, not probability-space SHAP; the independence assumption may not hold for correlated gene expression. Negative signed SHAP values are not automatically unimportant.

| Gene | Broad rank / 1,003 | Broad mean absolute SHAP | Fine rank / 1,003 | Fine mean absolute SHAP |
|---|---:|---:|---:|---:|
| GMPS | 780 | 1.0173 | 821 | 0.7807 |
| IMPDH2 | 962 | 0.7956 | 994 | 0.4880 |
| IMPDH1 | 1,003 | 0.4229 | 1,002 | 0.3808 |

All three genes rank toward the bottom of the selected feature set in both classifiers. Removing them raised broad accuracy by 0.43 percentage points but reduced fine accuracy by 0.87 points on this split. The three-gene-only model performed poorly: they are insufficient for identifying cell type/state by themselves. A top-100 SHAP model retained most broad classification accuracy but struggled more with fine labels. No statistical significance or genome-wide rank is claimed. SHAP quantifies model attribution, not causal biology.

**Interpretation for the research proposal:** weak discriminative importance does not imply biological irrelevance. The genes may have low or variable detectability, be expressed in many states, or reflect metabolic activity rather than cell identity. This is consistent with investigating expression patterns and neighborhood-based predictions of a transcriptomic signature rather than treating the three genes as robust identity markers.

### Which types and malignant states show higher expression?

Means are **equal-patient-weighted mean log1p counts per 10,000** within the sampled nuclei; each donor with that annotation contributes equally. Fraction detected is the sampled fraction with nonzero counts, not the average patient-level detection rate. The atlas's `cell_status` mapping was joined to each type/state; rank tables retain groups with �30 sampled nuclei and �3 sampled donors (18 broad and 55 fine groups qualified). These are descriptive comparisons, not differential expression tests.

**Highest broad categories by gene and compartment:**

| Gene | Compartment | Highest broad annotation | Mean | Nuclei / donors | Detected |
|---|---|---|---:|---:|---:|
| IMPDH1 | Malignant | OPC-neuronal-like | 0.0879 | 308 / 9 | 5.8% |
| IMPDH1 | TME | Vascular-associated | 0.0920 | 84 / 12 | 8.3% |
| IMPDH2 | Malignant | Hypoxic | 0.0957 | 1,387 / 12 | 8.4% |
| IMPDH2 | TME | Neurons (Exc) | 0.1122 | 415 / 12 | 9.2% |
| GMPS | Malignant | Proliferative | 0.4244 | 726 / 12 | 35.8% |
| GMPS | TME | Neurons (Inh) | 0.2874 | 274 / 9 | 34.7% |

**Fine state highlights (top eligible groups and recurring states):**

| Gene | Compartment | Fine annotation | Mean | Nuclei / donors | Detected |
|---|---|---|---:|---:|---:|
| IMPDH2 | Malignant | Proliferative NPC-OPC-like | 0.1508 | 100 / 12 | 12.0% |
| IMPDH2 | Malignant | Hypoxic 2 | 0.1452 | 381 / 12 | 6.3% |
| IMPDH2 | TME | Proliferative TAMs | 0.1584 | 57 / 12 | 5.3% |
| IMPDH2 | TME | Anti-inflammatory TAMs | 0.1434 | 135 / 9 | 1.5% |
| GMPS | Malignant | OPC-like 5 | 1.0002 | 96 / 3 | 30.2% |
| GMPS | Malignant | Proliferative nIPC-like | 0.4728 | 95 / 5 | 27.4% |
| GMPS | Malignant | Proliferative NPC-OPC-like | 0.4535 | 100 / 12 | 26.0% |
| GMPS | Malignant | Proliferative AC-OPC-like | 0.4311 | 531 / 12 | 39.2% |
| GMPS | TME | Proliferative TAMs | 0.4492 | 57 / 12 | 24.6% |

A potentially useful hypothesis is increased GMPS transcript expression in proliferative malignant states. Hypoxic/proliferative malignant states and some macrophage/neuronal states show relative IMPDH2 enrichment, but IMPDH2/IMPDH1 have sparse detection; a high mean in a rare population may reflect a few cells or donors. In particular, the high OPC-like 5 mean is supported by only three donors; prioritize states represented across more patients. Nuclei cannot establish protein abundance, enzymatic flux, GTP concentration or response to IMPDH inhibition. Test this on the full atlas with donor-aware pseudobulk/mixed models and independent data before making a biological claim.

### Results files and reproduction

- Broad [metrics](results/classification/annotation_coarse/metrics.json), [per-class report](results/classification/annotation_coarse/classification_report.csv), [all candidate SHAP ranks](results/classification/annotation_coarse/gene_importance.csv), [expression by label and atlas cell status](results/classification/annotation_coarse/expression_by_label_with_status.csv).
- Fine [metrics](results/classification/annotation_granular/metrics.json), [per-class report](results/classification/annotation_granular/classification_report.csv), [all candidate SHAP ranks](results/classification/annotation_granular/gene_importance.csv), [expression by label and atlas cell status](results/classification/annotation_granular/expression_by_label_with_status.csv).

Download and extract the 11.27 GB snRNA archive from GBM-Space (the H5AD expands to 62.41 GB). From the repository folder in a Python environment using `requirements.txt`:

```powershell
python classification.py "PATH\GBM_space_snRNA.h5ad" --inspect
python classification.py "PATH\GBM_space_snRNA.h5ad" --label annotation_coarse annotation_granular --patient donor_id --gene-column SYMBOL --expression raw --per-patient 1500 --features 1000 --out results/classification
python expression_summary.py "PATH\GBM_space_snRNA.h5ad" --out results/classification
```

The script reads selected HDF5 rows in bounded runs (not the entire atlas or image data). It runs both label levels in one pass, with one shared sample and patient split. The available scikit-learn environment uses 1.9.0; the synthetic smoke test verifies execution, but all reported numbers above are from the real atlas.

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

These positive correlations are weak. They are a complementary spatial descriptive analysis and do not replace the actual single-nucleus expression summaries in Section 2. The full descriptive output is in [results/spatial_state_associations.csv](results/spatial_state_associations.csv).

### Reproduce spatial experiments

```powershell
python spatial_pilot.py "PATH\spatial_data_visium\anndata" --section-list spatial_sections.txt --out results/spatial.json
python spatial_state_associations.py "PATH\spatial_data_visium\anndata" --section-list spatial_sections.txt --out results/spatial_state_associations.csv
python smoke_test.py
```

## 4. Next research steps

1. Expand the completed nucleus pilot to more or all nuclei, repeat patient-held-out folds, test regularization and convergence using validation donors, and confirm expression differences using donor-aware pseudobulk or mixed-effects analyses.
2. Expand Visium to multiple sections per patient; hold out patients, not spots or slides. Use nested patient-level validation to optimize a GraphSAGE/GAT model and compare with the strong ridge baseline. Quantify uncertainty at the patient level (not independent-spot bootstrap).
3. Explore distance-weighted edges, histological covariates and cell-state abundance only as clearly delineated additional experiments; remove possible target-derived features and evaluate context-only vs focal-only vs combined models. Perform repeated spatial shuffles.
4. Test additional independent GBM data; investigate whether the transcript signature predicts biochemical GTP biosynthesis using orthogonal measurements. This pilot does not establish a causal microenvironmental mechanism or therapy response.

## References / tutorials

- [GBM-Space atlas and data downloads](https://www.gbmspace.org/) and [CELLxGENE Explorer](https://www.gbmspace.org/cellxgene/).
- De Jong et al., *A spatiotemporal cancer cell trajectory underlies glioblastoma heterogeneity*, [Nature](https://doi.org/10.1038/s41586-026-11234-8). Data providers' Visium archive README documents gene feature types, spatial grid and deconvolution.
- [CELLxGENE hosted tutorials](https://cellxgene.cziscience.com/docs/04__Analyze%20Public%20Data/4_1__Hosted%20Tutorials): use left metadata panel for annotations and patient filters, center UMAP, right panel for IMPDH1/2 and GMPS visualization. The Explorer is suitable for exploratory views; use the H5AD for reproducible quantitative modeling.
- [Graph neural networks: A gentle introduction](https://www.youtube.com/watch?v=xFMhLp52qKI) (recommended video; not watched end-to-end in this pilot).
- [SHAP introduction](https://www.geeksforgeeks.org/machine-learning/leveraging-shap-values-for-model-insights-and-enhanced-performance/). For this particular linear classifier, the exact interventional score-space formula avoids the need for a separate SHAP package.
