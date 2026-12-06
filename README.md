# 🔍 The Practitioner's Cheat Sheet to Interpretable & Explainable AI (XAI)

> *"A 99% accurate black box that nobody trusts will never drive real strategic action. Our job is to turn raw predictions into a consumable open book."*

A structured, no-fluff reference guide for Data Scientists and ML/AI Engineers covering **Intrinsically Interpretable (Glass-Box) Models**, **Post-Hoc Machine Learning Explainers**, **Deep Learning Attribution**, and **LLM / Transformer Interpretability**.

---

## 🧭 Table of Contents
1. [Quick Decision Matrix: Which Method Pairs With Which Model?](#-quick-decision-matrix-which-method-pairs-with-which-model)
2. [Part 1: Classical & Tabular Machine Learning](#-part-1-classical--tabular-machine-learning)
   - [1A. Glass-Box (Intrinsically Interpretable) Models](#1a-glass-box-intrinsically-interpretable-models)
   - [1B. Post-Hoc Model-Agnostic & Tree Explainers](#1b-post-hoc-model-agnostic--tree-explainers)
   - [1C. Global Feature Behavior & Counterfactuals](#1c-global-feature-behavior--counterfactuals)
   - [Code Snippet: Tabular XAI (SHAP + EBM)](#code-snippet-tabular-xai-shap--ebm)
3. [Part 2: Deep Learning (Vision, Sequences & Tabular Nets)](#-part-2-deep-learning-vision-sequences--tabular-nets)
   - [2A. Gradient & Backpropagation Attribution](#2a-gradient--backpropagation-attribution)
   - [2B. Computer Vision & Spatial Saliency](#2b-computer-vision--spatial-saliency)
   - [2C. Concept-Based & Perturbation Methods](#2c-concept-based--perturbation-methods)
   - [Code Snippet: PyTorch Deep Learning Attribution (Captum)](#code-snippet-pytorch-deep-learning-attribution-captum)
4. [Part 3: Transformers, GenAI & LLMs](#-part-3-transformers-genai--llms)
   - [3A. Token & Attention Attribution](#3a-token--attention-attribution)
   - [3B. Mechanistic Interpretability & Activation Steering](#3b-mechanistic-interpretability--activation-steering)
   - [3C. Production LLM Observability & Trace Evals](#3c-production-llm-observability--trace-evals)
5. [⚠️ Practitioner Pitfalls & Rules of Thumb](#️-practitioner-pitfalls--rules-of-thumb)
6. [📚 Foundational Books, Papers & Toolkits](#-foundational-books-papers--toolkits)

---

## 🗺️ Quick Decision Matrix: Which Method Pairs With Which Model?

| Model Family | Best-Fit Method(s) | Scope | Primary Python Library | Practitioner Note |
| :--- | :--- | :--- | :--- | :--- |
| **Linear / Logistic / GLM** | Native Coefficients, Odds Ratios | Global & Local | `scikit-learn`, `statsmodels` | Always standardize features first if comparing coefficient magnitudes. |
| **GAMs / EBMs** | Shape Functions (`f_i(x_i)`) | Global & Local | `interpret`, `pyGAM` | Matches XGBoost accuracy on many tabular tasks while remaining 100% glass-box. |
| **Tree Ensembles (XGBoost, LightGBM, CatBoost, RF)** | **TreeSHAP**, Permutation Importance, ALE | Global & Local | `shap`, `scikit-learn`, `alibi` | Use `TreeExplainer` (exact & fast in polynomial time), **not** slow `KernelExplainer`. |
| **Any Black-Box Tabular / API** | **KernelSHAP**, **LIME**, **Anchors**, **DiCE** | Local / Counterfactual | `shap`, `lime`, `alibi`, `dice-ml` | Use **ALE** instead of PDP when features are strongly correlated. |
| **CNNs (ResNet, ConvNeXt, ViT)** | **Grad-CAM**, **Grad-CAM++**, **Score-CAM** | Local (Spatial) | `pytorch-grad-cam`, `captum` | Target the **final convolutional layer** before pooling for the best spatial resolution. |
| **PyTorch MLP / RNN / Multimodal** | **Integrated Gradients**, **DeepLIFT**, **LRP** | Local (Feature) | `captum`, `zennit` | Always pick a meaningful baseline tensor (e.g., zeros, blurred image, or median vector). |
| **Encoder/Decoder Transformers** | **Attention Rollout**, **Inseq**, **BertViz** | Token-level | `inseq`, `bertviz`, `captum` | Raw attention weights alone are **not** causal explanations—combine with gradients. |
| **Frontier / Open-Weight LLMs** | **Sparse Autoencoders (SAEs)**, Circuit Tracing | Mechanistic | `TransformerLens`, `SAELens`, `NNsight` | Inspects internal polysemantic neurons and unverbalized model reasoning. |

---

## 📊 Part 1: Classical & Tabular Machine Learning

### 1A. Glass-Box (Intrinsically Interpretable) Models
*Use these first. Before reaching for complex ensembles, test whether a transparent model meets your performance threshold.*

| Algorithm | How It Explains | Best Paired With | Practitioner Notes & Watchouts |
| :--- | :--- | :--- | :--- |
| **Linear & Ridge/Lasso Regression** | Exact feature weights ($\beta_i$) | Continuous targets, baseline tabular models | Requires linear relationships; multicollinearity distorts individual weight signs. |
| **Logistic Regression** | Log-odds & Odds Ratios ($e^{\beta_i}$) | Credit scoring, churn, regulated binary risk | Standardize numeric inputs (`StandardScaler`) before comparing feature importance. |
| **Decision Trees (CART)** | Exact `IF-THEN` decision paths | Rule extraction, stakeholder workshops | Visualize with `dtreeviz` rather than basic `plot_tree` to show leaf distributions. |
| **Explainable Boosting Machines (EBM)** | Additive 1D/2D feature shape functions | Tabular classification & regression | Part of **InterpretML**; captures non-linearities and pairwise interactions without losing transparency. |
| **Generalized Additive Models (GAMs)** | Smooth spline curves per feature | Energy forecasting, pricing, medical risk | Available via `pyGAM`; easy to spot non-monotonic domain anomalies immediately. |
| **RuleFit / Bayesian Rule Lists (`imodels`)** | Sparse, human-readable decision rules | Healthcare triage, fraud policy rules | Extracts compact rule sets directly from tree ensembles (`imodels` library). |

---

### 1B. Post-Hoc Model-Agnostic & Tree Explainers
*Use these when tree ensembles or black-box pipelines outperform glass-box baselines.*

| Method | Works Best With | Scope | How It Works & Practical Guidance |
| :--- | :--- | :--- | :--- |
| **TreeSHAP** | XGBoost, LightGBM, CatBoost, Random Forest, ExtraTrees | Global & Local | Computes exact Shapley values by traversing tree structures. Always prefer `shap.TreeExplainer` over model-agnostic approximations for tree models. |
| **KernelSHAP** | Any black-box model (SVMs, MLPs, stacked ensembles, APIs) | Global & Local | Weighted linear regression over feature coalitions. **Slow on large datasets**—summarize your background dataset using `shap.kmeans(X_train, 50)` first. |
| **shapiq (Shapley Interactions)** | Tree ensembles & tabular models | Local & Global | Goes beyond single-feature attribution to quantify **2-way and $k$-way feature interaction indices**. |
| **LIME** | Tabular, Text, and Image classifiers | Local | Fits a sparse linear surrogate around perturbed samples near a single prediction. **Watchout:** Explanations can vary between runs due to random sampling noise—fix `random_state` and check stability. |
| **Anchors** | Tabular & NLP classifiers | Local (Rule-based) | Finds high-precision `IF-THEN` rules ("anchors") that lock in a prediction regardless of other feature changes. Much clearer for business users than LIME weights. |

---

### 1C. Global Feature Behavior & Counterfactuals

| Method | Works Best With | What Question It Answers | Key Caveat |
| :--- | :--- | :--- | :--- |
| **Permutation Importance** | Any tabular model (`sklearn.inspection`) | *"How much does validation metric drop if feature $X_j$ is randomly shuffled?"* | Run on **validation/test data**, never training data. Correlated features split importance and look artificially weak. |
| **Partial Dependence Plots (PDP)** | Any tabular model | *"What is the average predicted outcome across values of feature $X_j$?"* | **Fails when features are correlated** because it averages over impossible synthetic data combinations. |
| **ICE (Individual Conditional Expectation)** | Any tabular model | *"How does each individual row's prediction change as $X_j$ varies?"* | Uncovers heterogeneous subgroups that flat PDP averages hide. |
| **Accumulated Local Effects (ALE)** | Correlated tabular datasets (`Alibi`, `Effector`) | *"How does the prediction change locally within narrow windows of $X_j$?"* | **Always prefer ALE over PDP** when features have strong collinearity. |
| **Counterfactuals (`DiCE`, `Alibi`)** | Differentiable or black-box tabular models | *"What is the smallest realistic change to inputs that flips the prediction?"* | Enforce immutability constraints (e.g., don't suggest changing `age` or `country` to get a loan approved). |

---

### Code Snippet: Tabular XAI (SHAP + EBM)

```python
import shap
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier

# 1. Glass-Box Alternative: Train an Explainable Boosting Machine (EBM)
ebm = ExplainableBoostingClassifier(random_state=42)
ebm.fit(X_train, y_train)
# Inspect exact per-feature shape functions: ebm.explain_global()

# 2. Post-Hoc TreeSHAP on XGBoost
model = xgb.XGBClassifier(n_estimators=200, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Use TreeExplainer for exact, fast Shapley values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# Local explanation for a single prediction (Waterfall plot)
shap.plots.waterfall(shap_values[0])

# Global feature impact + value direction (Beeswarm plot)
shap.plots.beeswarm(shap_values)
