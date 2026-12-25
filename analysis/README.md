# GBM-Space follow-up analysis

This package extends [biooth/GBM-Spatial-Project at 9882663](https://github.com/biooth/GBM-Spatial-Project/tree/98826631e91a0f476c8a51d94d9e17878d621ef2). The repository provides the sampling, H5AD helpers, classifiers, SHAP and Visium adjacency functions. The new scripts import these directly. The package omits raw data and caches.

## Results at a glance

[Three-page report](GBM_Findings.pdf) · [Python runner](run.py) · [All result tables](results/)

| Question | Results |
| --- | --- |
| How well were the states classified? | [Accuracy and macro F1](results/performance.csv) · [Broad states](results/mal_broad_test.csv) · [Fine states](results/mal_fine_test.csv) |
| Which genes contributed to AC-progenitor-like predictions? | [All nuclei](results/all_broad_AC.csv) · [Malignant nuclei](results/mal_broad_AC.csv) · [Patient sensitivity](results/AC_sensitivity.csv) |
| Which genes distinguish malignant states? | [Nine broad states](results/by_state_broad.csv) · [28 fine states](results/by_state_fine.csv) |
| Did the three guanine pathway genes rise in rank? | [Original task](results/all_broad_ranks.csv) · [Malignant-only task](results/mal_broad_ranks.csv) · [Repeated patient checks](results/sensitivity.csv) |
| How does expression vary by state within each tumor? | [Patient-level comparisons](results/within_patient_expression.csv) |
| Do neighbors improve spatial predictions? | [Nested validation](results/nested.csv) · [Original penalty](results/spatial.csv) · [Penalty sensitivity](results/spatial_sensitivity.csv) |

## Reproduce

Use the repository requirements. This run used numpy 2.4.6, scipy 1.17.1, pandas 2.3.3, h5py 3.16.0 and scikit-learn 1.9.1 (the original pin was 1.9.0). Use the [GBM-Space atlas](https://www.gbmspace.org/) snRNA file and the 11 sections listed in the repository's spatial_sections.txt. From the analysis folder, substitute actual local paths for these example paths.

```powershell
python run.py --repo "C:\GBM-Spatial-Project" --snrna "C:\data\GBM_space_snRNA.h5ad" --visium "C:\data\visium\anndata" --output "rerun"
```

Either data argument can be omitted to run just one arm. Choose a new output folder. Intermediates are cached there. The optional --skip-sensitivity flag skips extra broad classification fits. The original 100-iteration SGD models may emit convergence warnings. The sensitivity analysis uses a separate solver. Running all folds takes several minutes.

## Find an answer

- **performance.csv** contains original-split accuracy and macro F1. The omit models remove the three genes after the original normalization step, so the ablation tests the direct effect of those columns. Macro F1 uses the union of predicted and observed labels. Each *_test.csv gives precision, recall and support.
- **mal_broad_ranks.csv** and **mal_fine_ranks.csv** rank all 1,003 genes in malignant nuclei. The matching all_* tables cover all nuclei. Rows rank absolute interventional SHAP on linear one-vs-rest scores, averaged over validation nuclei and classes. Values depend on the scale of the fitted score. Compare ranks cautiously across models.
- **by_state_broad.csv** and **by_state_fine.csv** include every gene for each malignant output. Filter by state and sort rank_positive ascending to see which genes most affected that score in validation nuclei bearing that annotation. Use rank_all for the same score across all malignant validation nuclei. A blank positive rank means no validation examples of that state. Examine validation_n. Some states have very few examples. Positive weights raise the score as expression increases, holding other inputs fixed. signed contributions are relative to training means.
- **mal_broad_AC.csv** and **all_broad_AC.csv** give the two AC comparisons. These scores explain recognition of true atlas-labeled examples, including mistakes.
- **sensitivity.csv** and **AC_sensitivity.csv** give the converged one-vs-rest LIBLINEAR checks. The pilot rows describe validation patients on the original split. Other rows hold one donor out and use the remaining eleven to select features and fit the model. The gene panel can vary between folds and is shared across both tasks within a fold. For each fold, C = 1 / (0.0001 × training sample size). Accuracy in this file refers to the evaluation subset in that row. AC_sensitivity contains only the top 20 genes per fold.
- **within_patient_expression.csv** gives patient-level state means, detection fractions and comparisons against the remaining malignant nuclei. The difference is state mean minus other mean using log1p counts per 10,000. Every represented donor contributes once per gene and contrast. These post hoc summaries require independent confirmation.
- **nested.csv** gives the primary spatial result. Use target = signature, pair by outer patient and compare adjusted_both against adjusted_focal. Each fold holds out a whole section from a separate patient. Each inner fold recomputes the 256 most variable common non-target genes from nine training patients and standardizes the predictors in training only. The best mean inner R² determines alpha divided by training sample count. The outer model refits on ten patients. inner_scores.csv records the tuning curves. Repeated outer folds share training patients.
- **spatial.csv** records the original fixed ridge penalty of 10 and **spatial_sensitivity.csv** lists additional fixed penalties. The pilot row pools AT10, AT4 and AT5. These are distinct from the nested analysis. Both uses focal and immediate-neighbor expression means. Adjusted models also include focal log non-target depth and 70 shared inferred cell-state fractions. Shuffled models permute the aggregated messages once within each section. The inferred fractions may indirectly depend on targets. This analysis cannot establish independence from true composition. The three-gene signature is a transcript average, with no direct measurement of flux.

## Interpretation

The next experiment should separately test GMPS in proliferating malignant cells and IMPDH2 in hypoxic cells. For spatial prediction compare a graph model to both the focal baseline and simple neighbor averaging, holding all sections of one patient together. Check generalization on a separate cohort. No GNN superiority or causal growth effect was established.
