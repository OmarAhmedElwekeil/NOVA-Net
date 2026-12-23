# NOVA-Net

**Predicting the processing level of packaged foods (NOVA group 1–4) from nutrition facts, ingredient text and categories, with tuned manifold learning, clustering, neural and neuro-fuzzy classifiers, and metaheuristic hyperparameter optimisation.**

Final project for **AID 427 – New Trends in Data Science**, Egypt-Japan University of Science and Technology (E-JUST). Data: the United States subset of Open Food Facts.

---

## The problem

Ultra-processed food is linked to obesity, type 2 diabetes and heart disease, but processing level is not printed on food packages. The [NOVA classification](https://world.openfoodfacts.org/nova) rates processing from **1** (unprocessed or minimally processed) to **4** (ultra-processed). In Open Food Facts only **23.7%** of the 4.9 million products have a NOVA group.

NOVA-Net builds multi-class classifiers that predict `nova_group` for products that don't have one.

**Research question (Phase 2):** do metaheuristic optimisers (GA, PSO, Grey Wolf, Differential Evolution) find better hyperparameters for RBF and LVQ networks than random search with the same budget, and how do the tuned networks compare with a classical MLP and with tree-ensemble baselines?

<p align="center"><img src="paper/figures/pipeline.png" width="95%" alt="NOVA-Net pipeline"></p>

## Repository contents

```
NOVA-Net/
├── notebooks/
│   ├── NOVA_Net_Phase1_US.ipynb   # data, analysis, tuned reduction, feature selection, classical models (outputs included)
│   └── NOVA_Net_Phase2_US.ipynb   # clustering, MLP / Elman / RBF / LVQ / ANFIS, metaheuristic tuning (outputs included)
├── paper/
│   ├── main.tex                   # IEEE conference paper (LaTeX + TikZ pipeline diagram)
│   ├── figures/                   # all figures exported by the notebooks
│   └── NOVA_Net_paper.pdf         # compiled paper (22 pages)
├── docs/
│   └── NOVA-Net_Documentation.pdf # full documentation of both phases, organised by the cover sheet
└── README.md
```

## Dataset

| | |
|---|---|
| Source | [Open Food Facts](https://world.openfoodfacts.org/data), Parquet export on [Hugging Face](https://huggingface.co/datasets/openfoodfacts/product-database) (`food.parquet`, 7.9 GB) |
| License | Open Database License (ODbL) |
| Scope | Products whose `countries_tags` contains `en:united-states` |
| Size | 1,006,843 US products: 396,467 labeled, 610,376 unlabeled |
| Modelling sample | 120,000 labeled products (stratified), 80/20 split: 96,000 train / 24,000 test |
| Features | 84: nutrients per 100 g, missing flags, ingredient and additive counts, category and label tags, 20 SVD components of TF-IDF ingredient text |

The export is refreshed regularly, so counts shift slightly between downloads.

## Phase 1 — data, tuned reduction, feature selection, classical models

1. **Load** with DuckDB, keep US products, **flatten** nested nutrient records, **remove leakage** (`nova_groups*` and a `nova-group` entry hidden inside the nutrient list), **clean** impossible values.
2. **Explore**: imbalance (23:1), missingness (ingredient text missing for 1.6% of labeled vs 88.6% of unlabeled products), noise, correlations, sparsity, class overlap.
3. **Reduce** with 11 methods (PCA, SVD, LDA, Kernel PCA, SNE on the GPU, t-SNE, UMAP, metric / non-metric MDS, Isomap, LLE), each **tuned on a grid** (85 settings, run in parallel) and confirmed against its default on 3 fresh samples.
4. **Select features** with 12 methods (filter, wrapper, embedded, GA, binary PSO); wrappers and metaheuristics use a GPU-batched logistic regression.
5. **Classify** with logistic regression, kNN, decision tree, random forest and gradient boosting; full evaluation, 5-fold CV, ablations, related work.

## Phase 2 — clustering and metaheuristic-tuned neural / neuro-fuzzy models

1. **Clustering** before and after reduction: hierarchical, K-Means, fuzzy c-means (GPU), SOM (GPU), DBSCAN, on the original, PCA, UMAP and LDA spaces, with silhouette, Davies–Bouldin, Calinski–Harabasz, ARI, NMI and purity.
2. **Models** in PyTorch, trained as GPU **populations** (a whole optimiser generation at once): MLP, Elman recurrent network (feedback MLP), RBF network, LVQ (LVQ1 / LVQ2.1 / GLVQ), ANFIS.
3. **Hyperparameter optimisation** with random search, GA, PSO, GWO and DE at an equal budget; convergence, Friedman / Wilcoxon tests, landscapes, GPU speed-up.
4. **Evaluation** on the same test set as Phase 1: all metrics, confusion matrices, ROC, 3-fold CV, training and learning curves, McNemar's test against the Phase 1 best model, related work.

## Key results

| Result | Number |
|---|---|
| Best model overall | Random Forest (Phase 1): accuracy **0.942**, macro-F1 **0.920**, ROC-AUC 0.991 |
| Best network | Elman RNN, tuned: accuracy 0.919, macro-F1 0.894, ROC-AUC 0.987 |
| Effect of tuning (test macro-F1) | LVQ 0.666 → 0.797, RBF 0.695 → 0.816, ANFIS 0.698 → 0.784, Elman 0.880 → 0.894, MLP unchanged (0.882) |
| Optimiser comparison (24 evaluations, 1 seed) | Random search best average rank (2.0); Friedman p = 0.52, no significant difference |
| GPU population training | 5–8× faster than one setting at a time (MLP 7.8×, ANFIS 7.7×, Elman 5.4×, LVQ 5.1×) |
| Reduction | LDA keeps most class information in 2-D (kNN 82.3%); cosine distance lifts MDS by +15–18 pp; tuned Isomap / LLE did not survive confirmation |
| Clustering | Natural clusters are product types, not NOVA groups (ARI < 0.23 in every unsupervised space) |
| Feature selection | Binary PSO keeps 44 of 84 features for −0.005 macro-F1 |

**Limitations of the reported Phase 2 run.** To fit in about 15 minutes on one GPU, the optimiser study used a reduced budget: population 8, 2 generations (24 evaluations per run), **one seed**, 3-fold CV and a 2,000-product clustering sample. With this budget the optimiser comparison has little statistical power. The notebook's config cell holds the designed budget (population 16, 12 generations, 3 seeds, 5 folds, 4,000 products).

<p align="center">
  <img src="paper/figures/p2_convergence.png" width="95%" alt="Optimiser convergence">
  <img src="paper/figures/p2_all_models_f1.png" width="55%" alt="All models on the test set">
</p>

## How to reproduce

1. Open `notebooks/NOVA_Net_Phase1_US.ipynb` on a GPU machine (tested on a Lightning AI studio with an NVIDIA L40S; Colab works too) and run all cells. It downloads `food.parquet` from Hugging Face and writes cleaned tables, feature matrices, result tables and figures to `nova_outputs/`.
2. Run `notebooks/NOVA_Net_Phase2_US.ipynb`. It loads the Phase 1 outputs. Set the budget in its config cell.
3. Build the paper: `cd paper && latexmk -pdf main.tex` (needs `IEEEtran` and TikZ), or upload `paper/` to Overleaf.

## Roadmap

- [x] Phase 0: project proposal
- [x] Phase 1: data loading, cleaning and exploratory analysis; tuned linear and nonlinear reduction; feature selection; classical classifiers
- [x] Phase 2: clustering; MLP, Elman, RBF, LVQ and ANFIS with metaheuristic hyperparameter optimisation; research paper
- [ ] Full-budget optimiser study (population 16, 12 generations, 3+ seeds)
- [ ] Grouped splits over duplicate ingredient texts; all 396k labeled products; other countries

## Team

| Name | Student ID |
|---|---|
| Omar Ahmed Elwekeil | 320230172 |
| Ahmed Abdelmaksoud | 320230212 |

AID 427 – New Trends in Data Science · Lab section 4 · E-JUST

## Acknowledgements

Data from [Open Food Facts](https://world.openfoodfacts.org), available under the Open Database License.
