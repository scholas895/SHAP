# SHAP
Disease Malaria
# SHAP — Explainable AI for CPST-MalariaNet (Chapter 7)

> **Experiment 4** — SHAP and LIME evaluation of time-series and
> multimodal malaria-outbreak models.
> PhD thesis, Chapter 7 — *Explainable AI (XAI)*.
> Author: **Mbonihankuye Scholas**.

This repository contains the Jupyter notebook `exp4bdi.ipynb`, which:

1. Builds the **CPST panel** (Cyber · Physical · Social · Calendar time-series) from the Burundi malaria dataset `BdiDATASETS.xlsx`.
2. Trains **five models** on 1-month-ahead case prediction:
   - XGBoost (tree)
   - RandomForest (tree)
   - LSTM (sequence deep model)
   - TFT-like Transformer (sequence deep model)
   - **CPST_Tensor** (proposed tensor-fusion model — Cyber ⊗ Physical ⊗ Social)
3. Explains every model with **two post-hoc XAI methods**:
   - **SHAP** (TreeExplainer / GradientExplainer / KernelExplainer, auto-selected per model class)
   - **LIME** (LimeTabularExplainer, regression mode)
4. Evaluates **explanation quality** along three axes:
   - **Fidelity** (removal-based: Fid@5, Fid@10, deletion AUC)
   - **Stability** (Jaccard@3/5/10, Spearman ρ under Gaussian perturbation)
   - **Consistency** (SHAP-vs-LIME top-k overlap, rank ρ, sign agreement)
5. Produces **8 published tables** (`Table_7_1 … Table_7_8`) and **21 figures**
   (`fig7_1 … fig7_21`) — including novel-contribution figures that visualise
   the **Pareto trade-off between accuracy and explainability**,
   **domain-level attribution**, and **cross-model explanation agreement**.

The resulting `explanations_corpus.csv` is the input for **Chapter 8**
(decision-support experiment).

---

## 3. Key results (current run)

| Model | SHAP Fid@5 | LIME Fid@5 | Jaccard@5 | Consistency Top-5 |
|---|---|---|---|---|
| **XGBoost** | **0.548** | 0.520 | 1.000 | 0.792 |
| RandomForest | 0.398 | 0.373 | 1.000 | 0.833 |
| CPST_Tensor | 0.386 | 0.348 | 0.903 | 0.597 |

- Paired t-test on SHAP-vs-LIME fidelity (best-case): `t ≈ 1.6`, `p ≈ 0.12`
  → the two methods are **statistically indistinguishable in fidelity** but
  **strongly disagree on ranking** (Top-5 overlap ≈ 0.6), confirming the
  need for the **multi-explainer protocol** proposed in Chapter 7.
- **XGBoost** is the *most stable* explainer (Jaccard@5 = 1.0, ρ = 0.98).
- **CPST_Tensor** achieves the *most balanced* Cyber/Physical/Social
  attribution — the core argument for the tensor-fusion architecture.

Full tables and figures are in `results_exp4/`.

---

## 4. Dataset

The notebook reads **`BdiDATASETS.xlsx`** from the current working directory.
Sheet names are matched automatically (`resolve_sheet()`), so slight spelling
variations are tolerated. Expected sheets:

| Sheet (query) | Content |
|---|---|
| `2022`, `2023`, `2024` | Monthly malaria cases per health district (DS) |
| `precipitationmensuel30years` | 30-year monthly rainfall (station-level) |
| `Temperaturemoyen` | Monthly T<sub>max</sub>/T<sub>min</sub> |
| `Humiditerelatives stations` | Monthly RH<sub>max</sub>/RH<sub>min</sub> |
| `Niveau du Lac Tanganyika` | Lake Tanganyika water level |
| `Niveau d'eau de la RiviereRusiz` | Rusizi river level & discharge |

> ⚠️ **The dataset is NOT committed to this repository** — it belongs to the
> PhD data repository. Drop your local copy next to the notebook before running.

---

## 5. Installation

```bash
# 1. Clone
git clone https://github.com/scholas895/SHAP.git
cd SHAP

# 2. (Recommended) create a clean environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the notebook
jupyter notebook exp4bdi.ipynb
