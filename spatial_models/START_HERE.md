# GBM-Space | Reproduction and spatial experiment

Start with **summary/models.csv**. Read across each row. In the focal model, the spot sees its own data only. The neighbor model can use real adjacent spots too. The shuffled model gets false connections within the same slide. A useful model should beat both controls in new patients.

For the first 99-state run, the mean R² gain is +0.00303, with 6/11 patients better. The other two initializations give -0.00072 and -0.00118. The simple average gain over those three paired runs is +0.00038. All three use the same patients. These results give no reliable evidence of a spatial advantage. They do not rule out spatial organization.

## Explore without running Python

- **summary/patients.csv** compares all 11 test patients. AT10 and AT12 account for most of the initial gain. A negative R² means the model incurred more squared error than predicting the held-out patient's observed mean. That mean is a scoring reference unavailable at deployment.
- **graph/full/predictions.csv** contains each held-out spot, grid coordinates, observed RNA signature and all three predictions. The first row is the guide's worked example. Compare absolute errors by subtracting the measured score from each prediction and taking the magnitude.
- **summary/top_broad.csv** and **summary/top_fine.csv** give the highest absolute contributions for each true malignant state. Always inspect validation_n. A rank based on two nuclei carries little weight. Missing positive ranks mean no validation examples.
- **summary/rank_stability.csv** and **summary/AC_stability.csv** show the repeated broad analyses. AC stability counts top-five appearances. An absent gene had zero appearances in that task.
- **pilot/** contains the original full-sample classification experiments, per-class precision and recall, SHAP, gene removal and expression summaries, three-patient spatial pilot and state correlations.
- **nuclei/results/** contains the malignant comparison, ranks by state, solver checks and patient-level expression contrasts. The ablation removes the three columns after normalization. A label can correlate with a gene without being caused by it.
- **spatial/results/nested.csv** contains the ridge analysis. Filter target to signature, then compare adjusted_both and adjusted_focal by outer patient. The earlier pilot pools three patients, so its R² cannot be compared directly with patient-averaged R².
- **graph_data/** records the actual selected panels and the availability of estimated state fractions. Source H5AD files and large local working matrices are omitted.
- **graph/** has one subdirectory per experiment, including model weights for real graphs, predictions, training loss and test metrics. The first run includes 100 additional frozen-model graph shuffles per patient. These are a diagnostic, not 1,100 independent patient tests.

## How the second model works

The 1,003 genes in the nucleus classifier include the three genes we later want to predict. Reusing that list would reveal the answers. In each spatial fold we rank common non-target genes by the sum of their variances across training sections and select the top 1,003. Each section is one patient. The measured target is the mean over IMPDH1, IMPDH2 and GMPS of log(1 + 10,000 × gene count / non-target count total). Both models use the same transformation for expression. Log depth is an additional input. Estimated fractions are derived from expression and may indirectly encode target RNA. The 99 columns span the union of available states. Missing fractions receive the training mean, while unestimable or constant columns are disabled. Missing estimates do not imply the absence of a cell type. We repeat with 70 shared fractions and with no fractions.

Training-only standardization is followed by clipping at ±5. Each node generates two eight-dimensional tanh representations. A row-normalized adjacency matrix averages the second representation over adjacent spots. A dense tanh layer of width eight combines that message with the first representation, then a linear layer predicts the standardized score. The weights that create the messages are trained end to end. The matched focal model uses identity adjacency. The shuffled control randomly reassigns nodes to graph positions inside each section before training and testing, preserving graph structure. All three start from identical weights within a run.

The objective is half mean squared error, optimized over training spots with full-batch Adam at 0.002 for 24 updates. This fixed exploratory budget does not guarantee convergence. Seed 42 is the primary run. Seeds 43 and 44 change both initialization and shuffle draw. Each test graph is separate from training. Score R² and mean absolute error per patient, then average equally across patients. No independent cohort, clinical endpoint or biochemical assay was evaluated. The graph experiment is a one-hop learned message-passing network. It does not test attention or every GNN architecture.

## Reproduce

Use Python 3.11 with the packages in requirements-run.txt. From the unpacked folder, run the following to recompute summary tables from the enclosed results.

```powershell
python -m pip install -r requirements-run.txt
python summarize.py
```

For a full rerun, use the [GBM-Space atlas](https://www.gbmspace.org/) single-nucleus H5AD and the Visium anndata folder. Git must be installed to retrieve the pinned [GitHub revision](https://github.com/biooth/GBM-Spatial-Project/tree/63c164c52d82070e127b91dce442c3e15bc5b507). To work offline, add --repo pointing to a matching checkout with original line endings. Choose a fresh output directory. The script checks the original source files against source_manifest.json before running. No remote writes occur.

```powershell
python rerun.py --snrna "C:\data\GBM_space_snRNA.h5ad" --visium "C:\data\visium\anndata" --output "new_run"
```

The original scripts ran with scikit-learn 1.9.1, the version used for the repository follow-up. The earlier requirements file pins 1.9.0. The original neural pilot returned pooled R² -0.6317 here versus -0.6378 previously. Its training hit the 35-iteration limit. The initial logistic models also reached their iteration cap. Numerical results can vary slightly across platforms.

The original GitHub files were verified against their Git blob IDs and run locally. The new scripts are supplied separately here. The runner automates those component commands. Raw data, intermediate caches and the original repository remain separate. After rerunning, use the new output directory for the matching results. The original scripts are in the pinned repository. The guide identifies which functions to inspect.
