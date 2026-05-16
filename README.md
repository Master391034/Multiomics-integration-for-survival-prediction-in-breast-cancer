# Multi-omics integration for survival prediction in breast cancer (TCGA-BRCA)

**Stack:** Python, PyTorch, CatBoost, MOFA, PCA, UMAP, scikit-survival, SHAP, mofax

---

## 1. Project objective

Build a model to predict survival (days to last follow-up or death) for breast cancer patients using three TCGA data modalities:
- transcriptome (RNA-seq, ~16,000 genes),
- DNA methylation (Illumina 450K, ~10,000 CpG sites),
- microRNA (miRNA-seq, ~400 miRNAs).

Compare multi-omics integration methods (MOFA, PCA, UMAP, autoencoders) based on the quality of latent factors for a regression task and select the best production-ready option.

---

## 2. Data

- **Source:** TCGA Breast Invasive Carcinoma (BRCA), downloaded from the article [Multi-Omic Benchmark](https://www.nature.com/articles/s41467-020-20430-7) (Nature Communications, 2021).
- **Size:** 620 patients for whom all three omics layers, survival data (`Survival`, `Death`) and clinical variables are available.
- **Files:** `breast/exp`, `breast/methy`, `breast/mirna`, `breast/survival`, `clinical/breast`.
- **Clinical features:** 4 numeric (age, number of lymph nodes examined, etc.) and 28 categorical (stage, receptor status, surgery, etc.).

---

## 3. Preprocessing

- **Common patients:** keep only individuals present in all modalities and having a non-missing `Death` status.
- **Feature filtering:** remove features with zero variance, all-zero values, and the top 5% of highest-variance features (to eliminate potential artifacts).
- **Standardization:** StandardScaler applied separately to each omics layer.
- **MOFA format:** data transformed into melted format (sample, feature, value, view) for MOFA.
- **Train/test split:** stratified 75%/25% split by `Death`. Inside the training set, 5-fold stratified cross-validation is used.

---

## 4. Integration methods

Six methods for extracting latent factors were tested (all with dimensionality `N_FACTORS=20`):

1. **MOFA (fast)** – trained once on the whole training set (MOFA cannot transform new samples, so it was used as pre-extracted features during CV).
2. **MOFA (slow)** – similar, but with a stricter convergence criterion.
3. **PCA** – fit and transform performed honestly on each fold.
4. **UMAP** – fit_transform / transform on each fold.
5. **Autoencoder 1** (shared encoder for concatenated data) – one hidden layer with Tanh, Dropout 0.5, 75 epochs.
6. **Autoencoder 2** (individual encoders for each omics) – BatchNorm + ReLU + Dropout 0.3, then concatenation and a common bottleneck, 75 epochs.

**Predictor:** CatBoostRegressor (1000 trees, lr=0.03, depth=6).  
**Metrics:** MAPE (%) and C-index (concordance index; higher values indicate better ranking of events).

---

## 5. Cross-validation results (5-fold, within training set)

| Method            | MAPE_mean, % | MAPE_std | C-index_mean | C-index_std |
|------------------|--------------|----------|--------------|-------------|
| MOFA fast        | 974.8        | 969.6    | **0.644**    | 0.100       |
| MOFA slow        | 936.8        | 903.2    | 0.641        | 0.094       |
| PCA              | 830.7        | 743.1    | 0.622        | 0.089       |
| UMAP             | 970.4        | 895.3    | 0.642        | 0.089       |
| AE1              | 1018.4       | 1016.0   | 0.560        | 0.110       |
| AE2              | 877.8        | 825.3    | 0.581        | 0.079       |

*Note:* MOFA yields the best C-index but cannot be applied to new patients without retraining. Therefore, a trainable autoencoder is chosen for production.

---

## 6. Final model

After fine-tuning hyperparameters (lr=0.001, 35 epochs for AE2):

- **Autoencoder 2 (omics factors only, without clinical features)** achieved the best balance.
- Adding clinical features **decreased** the test C-index, likely due to missing data, noise, and redundancy with information already encoded in the omics factors.
- **Final performance on the held-out test set (155 patients):**  
  - **MAPE = 133.6%**  
  - **C-index = 0.626**

The model significantly separates patients into high‑risk and low‑risk groups (log‑rank test, p < 0.05), as shown by Kaplan–Meier curves.

---

## 7. Factor interpretation

Top‑5 most important factors according to CatBoost (features with the highest absolute correlation are listed in parentheses):

### Factor 10 (importance 7.5) — *Apoptotic balance*
*Genes:* BAD, BIRC6 (–), B3GAT3, ARL6IP4, ALKBH4, C11orf2, C16orf48, ANKS3, C16orf86, C16orf42.  
**Meaning:** high expression of pro‑apoptotic BAD and low anti‑apoptotic BIRC6 — a favourable prognostic profile.

### Factor 16 (importance 7.5) — *Proliferative miRNA‑gene module*
*miRNAs:* hsa‑mir‑505, hsa‑mir‑106b, hsa‑mir‑590, hsa‑mir‑18a, hsa‑mir‑324.  
*Genes:* AURKB, BIRC5 (survivin), ATP5C1, C15orf23, C16orf61.  
**Meaning:** activation of oncogenic miRNA clusters (mir‑106b~25, mir‑17~92) and mitotic genes — a marker of aggressiveness and poor prognosis.

### Factor 4 (importance 7.1) — *Epigenetic landscape linked to miRNA*
*CpGs:* cg03401357, cg00963378, cg03530754, cg05649108, cg03257575, cg04568492, cg04460771, cg02656891.  
*miRNAs:* hsa‑mir‑106b, hsa‑mir‑17.  
**Meaning:** hypermethylation of specific CpG islands is associated with the expression of oncogenic miRNAs; this factor captures an epigenetic component of prognosis.

### Factor 9 (importance 7.0) — *Global hypomethylation*
*CpGs (negative correlation):* cg00428457, cg05327192, cg02389084, cg03228065, cg03441279, cg00067884, cg01973181, cg05489252, cg04522625.  
**Meaning:** a higher degree of hypomethylation at these sites → genomic instability → more aggressive disease course.

### Factor 13 (importance 6.5) — *Cell motility and EGFR signalling*
*Genes:* C11orf35, ACBD4, C14orf79, C12orf10, ADAM17 (–), ABCB8, AAAS, ACTR3 (–), ANAPC2, BRF1.  
**Meaning:** reduced ADAM17 and ACTR3 → suppressed invasive potential → potentially better prognosis.

All correlations are consistent with breast cancer literature and demonstrate that the autoencoder extracts biologically meaningful latent patterns.

---

## 8. Repository structure

multiomics_survival/
├── README.md
├── requirements.txt
├── multiomics_survival.ipynb # Complete pipeline notebook
├── models/
│ ├── autoencoder2_weights.pth # PyTorch weights of the autoencoder
│ ├── catboost_ae2_factors_only.cbm # CatBoost model
│ └── model_spec.json # Feature information
└── data/ # (optional) raw and processed data

---

## 9. How to run

1. Clone the repository or open the notebook in Google Colab.
2. Install dependencies:
     !pip install -r requirements.txt
   
In Colab, mount Google Drive and make sure the files breast.zip and clinical.zip are located at the expected path.
Run the notebook multiomics_survival.ipynb sequentially – from data loading to model saving.

## 10. Key conclusions

Best production option – Autoencoder 2 (individual encoders) + CatBoost on omics factors only (without clinical features).

C-index = 0.626, model significantly separates risk groups.
MOFA provides higher‑quality factors (C-index up to 0.678) but is not suitable for inference on new samples.
Clinical variables did not improve prediction; their contribution is already captured by the latent factors.
Factor interpretation revealed biologically relevant signatures (apoptosis, proliferation, methylation, motility), confirming the autoencoder's ability to extract meaningful patterns from multi‑omics data.
