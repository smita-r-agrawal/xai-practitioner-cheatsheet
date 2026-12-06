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
```

---

## 🧠 Part 2: Deep Learning (Vision, Sequences & Tabular Nets)

### 2A. Gradient & Backpropagation Attribution
*Works with differentiable PyTorch / TensorFlow models (`Captum`, `Zennit`).*

| Method | Best Paired With | How It Works | Practitioner Notes |
| :--- | :--- | :--- | :--- |
| **Vanilla Saliency** | CNNs, MLPs | Computes raw gradient $\frac{\partial y}{\partial x_i}$ of output w.r.t. input. | Noisy and suffers from **gradient saturation** in ReLU networks. Use as a sanity check only. |
| **SmoothGrad** | CNNs, Vision & Signal models | Averages gradients across many noisy copies of the input ($x + \mathcal{N}(0, \sigma^2)$). | Dramatically sharpens noisy saliency maps; pairs well with Integrated Gradients. |
| **Integrated Gradients (IG)** | Tabular NNs, NLP Embeddings, Vision | Integrates gradients along a straight path from a **baseline** $x'$ to input $x$. | Satisfies **Completeness** (attributions sum to $F(x) - F(x')$). Choosing the right baseline (zero vector vs. mean vs. blur) is critical. |
| **DeepLIFT** | Feedforward & Convolutional NNs | Compares each neuron's activation to a reference activation and backpropagates differences. | Faster than Integrated Gradients; handles zero-gradient ReLU dead zones cleanly. |
| **Layer-wise Relevance Propagation (LRP)** | Deep Vision & Sequence models (`Zennit`) | Redistributes prediction score backward layer-by-layer using conservation rules. | Produces crisp pixel/feature attributions; works reliably across deep architectures. |

---

### 2B. Computer Vision & Spatial Saliency
*Supported via `pytorch-grad-cam` and `Captum`.*

| Method | Best Paired With | Strength & Use Case |
| :--- | :--- | :--- |
| **Grad-CAM** | CNNs (ResNet, EfficientNet, DenseNet) | Uses gradients flowing into the **last conv layer** to produce coarse localization heatmaps. |
| **Grad-CAM++** | Multi-object or fine-grained vision tasks | Uses weighted pixel-wise gradients; outperforms standard Grad-CAM when multiple instances appear in one image. |
| **Score-CAM** | Vision models with noisy gradients | Gradient-free; measures forward-pass confidence increase when masking the image with each activation map. |
| **Attention Rollout / Eigen-CAM** | Vision Transformers (ViTs) & Hybrid CNN-ViTs | Aggregates attention matrices across layers (accounting for residual connections) to highlight patch importance. |

---

### 2C. Concept-Based & Perturbation Methods

| Method | Best Paired With | What It Does |
| :--- | :--- | :--- |
| **TCAV (Testing with Concept Activation Vectors)** | Any deep neural network (`Captum`) | Tests whether high-level human concepts (e.g., *"striped texture"*, *"cloud cover"*) positively or negatively influence a class prediction using directional derivatives. |
| **Feature Ablation / Occlusion** | Vision, Time-Series, Multimodal | Systematically masks sliding windows or feature groups and measures prediction drop. Model-agnostic and intuitive, though computationally heavier. |

---

### Code Snippet: PyTorch Deep Learning Attribution (Captum)

```python
import torch
from captum.attr import IntegratedGradients, LayerGradCam, NoiseTunnel

model.eval()

# 1. Integrated Gradients + SmoothGrad (NoiseTunnel) for Tabular/Embedding Inputs
ig = IntegratedGradients(model)
nt = NoiseTunnel(ig)

baseline = torch.zeros_like(input_tensor)
attributions = nt.attribute(
    input_tensor,
    baselines=baseline,
    nt_type="smoothgrad",
    nt_samples=25,
    target=predicted_class
)

# 2. Layer Grad-CAM for a Convolutional Neural Network (e.g., ResNet layer4)
gradcam = LayerGradCam(cnn_model, cnn_model.layer4[-1])
spatial_attr = gradcam.attribute(image_tensor, target=predicted_class)
```

---

## 🤖 Part 3: Transformers, GenAI & LLMs

### 3A. Token & Attention Attribution

| Method / Tool | Best Paired With | What It Reveals |
| :--- | :--- | :--- |
| **Inseq** | Hugging Face Causal & Seq2Seq LLMs | Token-level feature attribution during autoregressive text generation (supports Integrated Gradients, Attention, and Contrastive Attribution). |
| **Attention Rollout & Flow** | BERT, RoBERTa, ViT, Encoder-Decoders | Tracks how token information mixes across self-attention layers and residual skip connections. |
| **BertViz** | Encoder & Decoder Transformers | Interactive head-by-head and layer-by-layer attention visualization (`head_view`, `model_view`). |
| **ICX360 (IBM)** | Enterprise LLMs & RAG pipelines | Context-level attribution identifying which prompt spans or retrieved chunks drove an LLM response. |

---

### 3B. Mechanistic Interpretability & Activation Steering
*Opening up the internal circuits and superposition geometry of large language models.*

| Method / Tool | Best Paired With | How It Works |
| :--- | :--- | :--- |
| **Sparse Autoencoders (SAEs)** | Open-weight LLMs (`SAELens`, `Sparsify`) | Decomposes dense, polysemantic MLP/residual activations into sparse, human-interpretable monosemantic features. |
| **Activation Patching / Causal Tracing** | GPT-style Transformers (`TransformerLens`, `NNsight`) | Swaps hidden activations between clean and corrupted runs to pinpoint exact layers/heads causally responsible for a fact or behavior. |
| **Circuit Tracing & Probes** | Safety & Alignment auditing (`pyvene`, `Neuronpedia`) | Maps end-to-end subgraphs of attention heads and features driving specific reasoning or refusal behaviors. |

---

### 3C. Production LLM Observability & Trace Evals
*When explaining multi-step RAG and Agentic pipelines in production.*

| Tool | Focus Area | Why It Matters |
| :--- | :--- | :--- |
| **Arize Phoenix** | Open-source OpenTelemetry tracing & RAG evals | Traces retrieval relevance, context hallucination, and tool-call execution step-by-step. |
| **Langfuse / Braintrust** | Production LLM trace scoring & regression evals | Links prompt versions, retrieved chunks, and automated LLM-as-a-judge scores for auditability. |

---

## ⚠️ Practitioner Pitfalls & Rules of Thumb

1. **Garbage In, Garbage Out Still Rules:** No XAI library can rescue leaky features, mislabeled targets, or poorly engineered domain variables. Spend your freed-up AI coding time on EDA and feature engineering first.
2. **Never Explain Overfit Noise:** Always compute SHAP, Permutation Importance, and PDP/ALE on a **held-out validation/test set**. Explaining training predictions only shows what the model memorized.
3. **Beware Correlated Features:**
   - Standard **PDP** breaks when features are correlated—use **ALE** instead.
   - **Permutation Importance** splits credit between correlated features, making both look artificially unimportant.
   - **TreeSHAP** (`feature_perturbation="tree_path_dependent"`) follows empirical data distributions, whereas interventional SHAP breaks feature correlations—know which causal question you are asking.
4. **Attention $\neq$ Explanation:** High attention weights on a token do not prove that token caused the output; pair attention maps with gradient-based attribution (`Integrated Gradients` or `Inseq`).
5. **Match the Explanation to the Audience:**
   - **Regulators / Risk Committees:** Glass-box models (EBM, Logistic Regression) + global monotonicity checks.
   - **End Users / Customers:** Actionable counterfactuals (*"Increase savings buffer by $X"*).
   - **Data Scientists / ML Engineers:** SHAP beeswarms, error slice analysis, Integrated Gradients, and activation traces.

---

## 📚 Foundational Books, Papers & Toolkits

* 📖 **Book:** [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) — Christoph Molnar (The essential practitioner handbook)
* 🛠️ **Tabular & General XAI:** [SHAP](https://github.com/shap/shap) | [InterpretML](https://github.com/interpretml/interpret) | [Alibi Explain](https://github.com/SeldonIO/alibi) | [DiCE Counterfactuals](https://github.com/interpretml/DiCE) | [imodels](https://github.com/csinva/imodels)
* 🔥 **PyTorch & Vision XAI:** [Captum](https://captum.ai/) | [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) | [Zennit](https://github.com/chr5tphr/zennit) | [Quantus (XAI Evaluation)](https://github.com/understandable-machine-intelligence-lab/Quantus)
* 🤖 **Transformers & Mechanistic Interpretability:** [Inseq](https://github.com/inseq-team/inseq) | [BertViz](https://github.com/jessevig/bertviz) | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | [SAELens](https://github.com/jbloomAus/SAELens) | [NNsight](https://nnsight.net/)

---

*Curated by **Smita Agrawal** — Senior Data Scientist & AI Practitioner. Feel free to fork, star, or open a PR with your favorite XAI workflows!*
