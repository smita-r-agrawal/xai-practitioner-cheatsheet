# 🔍 The Practitioner's Cheat Sheet to Interpretable & Explainable AI (XAI)

> *"A 99% accurate black box that nobody trusts will never drive real strategic action. Our job is to turn raw predictions into a consumable open book."*

A structured, no-fluff reference guide for Data Scientists and ML/AI Engineers covering **Intrinsically Interpretable (Glass-Box) Models**, **Post-Hoc Machine Learning Explainers**, **Deep Learning Attribution**, and **LLM / Transformer Interpretability**.

> **Interpretable vs. explainable:** an *interpretable* model is one whose decision logic you can read directly (coefficients, rules, shape functions). An *explanation* method is a second model or procedure that approximates *why* a black box behaved as it did. Explanations can be wrong; interpretable models cannot disagree with themselves. ([Rudin, 2019](https://arxiv.org/abs/1811.10154))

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
   - [2D. Data Attribution (Which Training Examples Drove This?)](#2d-data-attribution-which-training-examples-drove-this)
   - [Code Snippet: PyTorch Deep Learning Attribution (Captum)](#code-snippet-pytorch-deep-learning-attribution-captum)
4. [Part 3: Transformers, GenAI & LLMs](#-part-3-transformers-genai--llms)
   - [3A. Token, Context & Attention Attribution](#3a-token-context--attention-attribution)
   - [3B. Mechanistic Interpretability & Activation Steering](#3b-mechanistic-interpretability--activation-steering)
   - [3C. Production LLM Observability & Trace Evals](#3c-production-llm-observability--trace-evals)
5. [✅ Evaluating Your Explanations](#-evaluating-your-explanations)
6. [⚠️ Practitioner Pitfalls & Rules of Thumb](#️-practitioner-pitfalls--rules-of-thumb)
7. [⚖️ Regulatory Context](#️-regulatory-context)
8. [📚 Foundational Books, Papers & Toolkits](#-foundational-books-papers--toolkits)

---

## 🗺️ Quick Decision Matrix: Which Method Pairs With Which Model?

| Model Family | Best-Fit Method(s) | Scope | Primary Python Library | Practitioner Note |
| :--- | :--- | :--- | :--- | :--- |
| **Linear / Logistic / GLM** | Native Coefficients, Odds Ratios | Global & Local | `scikit-learn`, `statsmodels` | Standardize features before comparing coefficient magnitudes (or report effects per meaningful unit change). |
| **GAMs / EBMs** | Shape Functions (`f_i(x_i)`) | Global & Local | `interpret`, `pyGAM` | Often competitive with gradient-boosted trees on tabular data; check on your own data rather than assuming parity. Stays readable as long as you keep the number of interaction terms small. |
| **Tree Ensembles (XGBoost, LightGBM, CatBoost, RF)** | **TreeSHAP**, Permutation Importance, ALE | Global & Local | `shap`, `scikit-learn`, `effector` | Use `TreeExplainer` (exact for the tree model, polynomial time), **not** the slow, sampling-based `KernelExplainer`. |
| **Any Black-Box Tabular / API** | **KernelSHAP**, **LIME**, **Anchors**, **DiCE** | Local / Counterfactual | `shap`, `lime`, `alibi`*, `dice-ml` | Use **ALE** instead of PDP when features are strongly correlated. |
| **CNNs (ResNet, EfficientNet, ConvNeXt)** | **Grad-CAM**, **Grad-CAM++**, **Score-CAM** | Local (Spatial) | `pytorch-grad-cam`, `captum` | Target the **last convolutional block** (e.g. `layer4[-1]` in ResNet) for the best semantics-vs-resolution trade-off. |
| **Vision Transformers (ViT, DeiT, Swin)** | Gradient-weighted attention / relevance (Chefer et al.), Attention Rollout, Grad-CAM with a `reshape_transform` | Local (Spatial) | `pytorch-grad-cam`, `captum` | No conv feature map exists—tokens must be reshaped back into a patch grid. Plain rollout is class-agnostic. |
| **PyTorch MLP / RNN / Multimodal** | **Integrated Gradients**, **DeepLIFT**, **LRP** | Local (Feature) | `captum`, `zennit` | Always pick a meaningful baseline tensor (e.g., zeros, blurred image, or median vector). |
| **Encoder/Decoder Transformers & LLMs (input attribution)** | **Inseq**, Captum `LLMAttribution`, **ICX360**, Attention Rollout, **BertViz** | Token / Context-level | `inseq`, `captum`, `icx360`, `bertviz` | Raw attention weights alone are **not** faithful explanations—prefer gradient or perturbation attribution. |
| **Open-Weight LLMs (internals)** | **Sparse Autoencoders (SAEs)**, Activation Patching, Circuit Tracing, Probes | Mechanistic | `TransformerLens`, `SAELens`, `NNsight`, `circuit-tracer` | Needs weight + activation access, so it does **not** apply to closed API-only models. Research-grade: results are hypotheses to test, not audit evidence. |

\* *Alibi Explain moved from Apache 2.0 to the Business Source License (BSL 1.1) in January 2024—check its licence before using it in a commercial product. For ALE, `effector` and `PyALE` are permissively licensed alternatives.*

---

## 📊 Part 1: Classical & Tabular Machine Learning

### 1A. Glass-Box (Intrinsically Interpretable) Models
*Use these first. Before reaching for complex ensembles, test whether a transparent model meets your performance threshold.*

| Algorithm | How It Explains | Best Paired With | Practitioner Notes & Watchouts |
| :--- | :--- | :--- | :--- |
| **Linear & Ridge/Lasso Regression** | Feature weights ($\beta_i$) | Continuous targets, baseline tabular models | Assumes additive (linear-in-parameters) effects; multicollinearity makes individual weights unstable and can flip signs. Ridge/Lasso coefficients are shrunk, and Lasso picks arbitrarily among correlated features. |
| **Logistic Regression** | Log-odds & Odds Ratios ($e^{\beta_i}$) | Credit scoring, churn, regulated binary risk | Standardize numeric inputs (`StandardScaler`) before comparing magnitudes; note scikit-learn applies L2 regularization by default, which shrinks coefficients. |
| **Decision Trees (CART)** | Exact `IF-THEN` decision paths | Rule extraction, stakeholder workshops | Only interpretable while shallow (≈ depth ≤ 4–5). Visualize with `dtreeviz` rather than basic `plot_tree` to show leaf distributions. Unstable: small data changes can produce a very different tree. |
| **Explainable Boosting Machines (EBM)** | Additive 1D/2D feature shape functions | Tabular classification & regression | Part of **InterpretML**; captures non-linearities and selected pairwise interactions while staying inspectable. |
| **Generalized Additive Models (GAMs)** | Smooth spline curves per feature | Energy forecasting, pricing, medical risk | Available via `pyGAM` (or `statsmodels` GAMs); easy to spot non-monotonic domain anomalies. |
| **Monotonic-constrained GBMs** | Guaranteed direction of effect per feature | Credit, pricing, insurance | `monotone_constraints` in XGBoost / LightGBM / CatBoost. Not fully glass-box, but enforces domain logic regulators expect (e.g. risk never falls as debt rises). |
| **Rule Lists & Rule Sets (`imodels`)** | Sparse, human-readable decision rules | Healthcare triage, fraud policy rules | **RuleFit** extracts candidate rules from a tree ensemble and selects a sparse set with Lasso. **Bayesian Rule Lists** instead mine frequent patterns and fit an ordered `IF-ELSE` list. Both available in `imodels`. |

---

### 1B. Post-Hoc Model-Agnostic & Tree Explainers
*Use these when tree ensembles or black-box pipelines outperform glass-box baselines.*

| Method | Works Best With | Scope | How It Works & Practical Guidance |
| :--- | :--- | :--- | :--- |
| **TreeSHAP** | XGBoost, LightGBM, CatBoost, Random Forest, ExtraTrees | Local (aggregate for Global) | Computes exact Shapley values for tree models in polynomial time by exploiting tree structure. Always prefer `shap.TreeExplainer` over model-agnostic approximations for trees. See Pitfall 3 for the *path-dependent vs. interventional* choice. |
| **KernelSHAP** | Any black-box model (SVMs, MLPs, stacked ensembles, APIs) | Local (aggregate for Global) | Weighted linear regression over sampled feature coalitions; an approximation. **Slow**—summarize your background data with `shap.kmeans(X_train, 50)` or `shap.sample(...)`. Assumes feature independence when "removing" features. |
| **shapiq (Shapley Interactions)** | Tree ensembles & tabular models | Local & Global | Goes beyond single-feature attribution to quantify **pairwise and $k$-way feature interaction indices**. |
| **LIME** | Tabular, Text, and Image classifiers | Local | Fits a sparse, locally weighted linear surrogate on perturbed samples around one prediction. **Watchout:** explanations vary between runs and are sensitive to the kernel width—fix `random_state`, re-run, and check stability. |
| **Anchors** | Tabular & NLP classifiers | Local (Rule-based) | Finds `IF-THEN` rules ("anchors") under which the prediction stays the same **with high probability** (a precision threshold, e.g. 95%) when other features are perturbed. Often clearer for business users than LIME weights. |

> **Shapley ≠ causal.** SHAP values describe how the *model* distributes a prediction across its inputs; they say nothing about what would happen in the real world if you changed a feature.

---

### 1C. Global Feature Behavior & Counterfactuals

| Method | Works Best With | What Question It Answers | Key Caveat |
| :--- | :--- | :--- | :--- |
| **Permutation Importance** | Any tabular model (`sklearn.inspection`) | *"How much does the metric drop if feature $X_j$ is randomly shuffled?"* | Held-out data tells you what matters for **generalization**; training data tells you what the model **relies on**—a large gap signals overfitting. With correlated features, credit is split between them and shuffling creates unrealistic rows. |
| **Partial Dependence Plots (PDP)** | Any tabular model | *"What is the average predicted outcome across values of feature $X_j$?"* | **Misleading when features are correlated**, because it averages over unrealistic synthetic combinations. Also hides heterogeneous effects. |
| **ICE (Individual Conditional Expectation)** | Any tabular model | *"How does each individual row's prediction change as $X_j$ varies?"* | Uncovers heterogeneous subgroups that flat PDP averages hide. Same extrapolation caveat as PDP. |
| **Accumulated Local Effects (ALE)** | Correlated tabular datasets (`effector`, `PyALE`, `alibi`) | *"How does the prediction change locally within narrow windows of $X_j$?"* | **Prefer ALE over PDP** when features are strongly correlated. Interpretation is relative to the average prediction, and results depend on bin choice. |
| **Global Surrogate** | Any black box | *"What simple model best mimics the black box?"* | Fit a shallow tree or linear model to the black box's predictions; **report its fidelity ($R^2$ / accuracy vs. the black box)**—a low-fidelity surrogate explains nothing. |
| **Counterfactuals (`DiCE`, `alibi`)** | Differentiable or black-box tabular models | *"What small, realistic change to inputs flips the prediction?"* | Enforce immutability constraints (e.g., don't suggest changing `age` or `country` to get a loan approved) and plausibility (stay on the data manifold). Generate several diverse options. |

---

### Code Snippet: Tabular XAI (SHAP + EBM)

```python
import shap
import xgboost as xgb
from interpret import show
from interpret.glassbox import ExplainableBoostingClassifier

# 1. Glass-Box Alternative: Train an Explainable Boosting Machine (EBM)
ebm = ExplainableBoostingClassifier(random_state=42)
ebm.fit(X_train, y_train)
show(ebm.explain_global())            # per-feature shape functions
show(ebm.explain_local(X_test[:5], y_test[:5]))

# 2. Post-Hoc TreeSHAP on XGBoost (binary classification)
model = xgb.XGBClassifier(n_estimators=200, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# TreeExplainer: exact, fast Shapley values for tree models.
# For a binary XGBoost classifier the values are in LOG-ODDS units, not probability.
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# Local explanation for a single prediction (Waterfall plot)
shap.plots.waterfall(shap_values[0])
# For multiclass models, pick a class: shap_values[0, :, class_idx]

# Global feature impact + value direction (Beeswarm plot)
shap.plots.beeswarm(shap_values)
```

---

## 🧠 Part 2: Deep Learning (Vision, Sequences & Tabular Nets)

### 2A. Gradient & Backpropagation Attribution
*Works with differentiable PyTorch / TensorFlow models (`Captum`, `Zennit`).*

| Method | Best Paired With | How It Works | Practitioner Notes |
| :--- | :--- | :--- | :--- |
| **Vanilla Saliency** | CNNs, MLPs | Computes the raw gradient $\frac{\partial y}{\partial x_i}$ of the output w.r.t. the input. | Noisy, and only local: it suffers from **gradient saturation** (a feature can matter a lot yet have ~zero gradient). Use as a quick sanity check only. |
| **SmoothGrad** | CNNs, Vision & Signal models | Averages gradients across many noisy copies of the input ($x + \mathcal{N}(0, \sigma^2)$). | Visibly reduces noise in saliency maps; can wrap any gradient method, including Integrated Gradients (Captum `NoiseTunnel`). |
| **Integrated Gradients (IG)** | Tabular NNs, NLP Embeddings, Vision | Integrates gradients along a straight path from a **baseline** $x'$ to input $x$. | Satisfies **Completeness** (attributions sum to $F(x) - F(x')$) and Implementation Invariance. The baseline choice (zero vector vs. mean vs. blur) changes the answer—report it. Check the convergence delta. |
| **DeepLIFT** | Feedforward & Convolutional NNs | Compares each neuron's activation to a reference activation and backpropagates the differences. | One backward pass, so much faster than IG; avoids the zero-gradient problem. Satisfies summation-to-delta, but is **not** implementation-invariant and results depend on the reference. |
| **Layer-wise Relevance Propagation (LRP)** | Deep Vision & Sequence models (`Zennit`) | Redistributes the prediction score backward layer-by-layer using conservation rules. | Produces crisp attributions, but quality depends on choosing the right **rule per layer type** (ε, γ, $z^+$ …). Transformers need dedicated rules (e.g. AttnLRP). |

---

### 2B. Computer Vision & Spatial Saliency
*Supported via `pytorch-grad-cam` and `Captum`.*

| Method | Best Paired With | Strength & Use Case |
| :--- | :--- | :--- |
| **Grad-CAM** | CNNs (ResNet, EfficientNet, DenseNet) | Weights the **last conv layer's** feature maps by their pooled gradients to produce a coarse, class-specific localization heatmap. |
| **Grad-CAM++** | Multi-object or fine-grained vision tasks | Uses higher-order, pixel-wise weighting of gradients; designed to localize better than Grad-CAM when several instances of a class appear in one image. |
| **Score-CAM** | Vision models with noisy gradients | Gradient-free; weights each activation map by how much the target score rises when the input is masked with that (upsampled) map. Slower—one forward pass per channel. |
| **Eigen-CAM** | CNNs and hybrid CNN-ViTs | Projects activations onto their first principal component. Class-agnostic and gradient-free—shows *what the layer focuses on*, not *why a class was chosen*. |
| **Attention Rollout** | Vision Transformers (ViTs) | Multiplies attention matrices across layers (adding the identity for residual connections) to estimate patch importance. Class-agnostic; prefer gradient-weighted variants (Chefer et al., 2021) for class-specific maps. |

---

### 2C. Concept-Based & Perturbation Methods

| Method | Best Paired With | What It Does |
| :--- | :--- | :--- |
| **TCAV (Testing with Concept Activation Vectors)** | Any deep neural network (`Captum`) | Tests whether a high-level human concept (e.g., *"striped texture"*, *"cloud cover"*) influences a class prediction, using directional derivatives along a learned concept direction. Needs curated concept example sets plus random-set significance testing. |
| **Feature Ablation / Occlusion** | Vision, Time-Series, Multimodal | Systematically masks sliding windows or feature groups and measures the prediction drop. Model-agnostic and intuitive, though computationally heavier; masked inputs may be out-of-distribution. |
| **RISE** | Image classifiers (black-box) | Averages many random masks weighted by the model's score on each masked image. No gradients or internals needed. |
| **Concept Bottleneck Models (CBMs)** | Vision / medical imaging with annotated concepts | *Interpretable by design:* the network first predicts human-defined concepts (e.g. "bone spur present"), then the label only from those concepts—so experts can inspect and even correct concepts at test time. Needs concept labels; can lose accuracy if concepts are incomplete. |
| **Prototype Networks (ProtoPNet)** | Fine-grained image classification | *Interpretable by design:* classifies by comparing image patches to learned prototype patches ("this looks like that"). Check that prototypes are genuinely meaningful—similarity in latent space may not match human perception. |

---

### 2D. Data Attribution (Which Training Examples Drove This?)
*Feature attribution asks "which inputs mattered"; data attribution asks "which training examples taught the model this".*

| Method | Best Paired With | What It Does |
| :--- | :--- | :--- |
| **Influence Functions** | Differentiable models (smaller nets; approximations for LLMs) | Estimates how a prediction would change if one training example were up-weighted or removed. Approximations can be fragile in deep, non-convex networks. |
| **TracIn** | Any model trained with gradient descent and saved checkpoints | Sums gradient dot-products between a training and a test example across training checkpoints. Simple and scalable. |
| **TRAK / Datamodels** | Large vision & language models (`trak`) | Uses random projections of gradients to approximate the effect of training subsets efficiently. Good for finding mislabeled data and data leakage. |
| **Data Shapley** | Tabular / small models (`OpenDataVal`, `pydvl`) | Shapley values over training examples to value data quality. Very expensive; use approximations (KNN-Shapley, Data Banzhaf). |

---

### Code Snippet: PyTorch Deep Learning Attribution (Captum)

```python
import torch
from captum.attr import IntegratedGradients, LayerGradCam, LayerAttribution, NoiseTunnel

model.eval()

# 1. Integrated Gradients + SmoothGrad (NoiseTunnel) for Tabular/Embedding Inputs
ig = IntegratedGradients(model)
nt = NoiseTunnel(ig)

baseline = torch.zeros_like(input_tensor)
attributions = nt.attribute(
    input_tensor,
    baselines=baseline,
    nt_type="smoothgrad",
    nt_samples=25,          # cost ≈ nt_samples × IG n_steps forward/backward passes
    target=predicted_class,
)

# Sanity-check completeness on plain IG: delta should be close to 0
ig_attr, delta = ig.attribute(input_tensor, baselines=baseline,
                              target=predicted_class, return_convergence_delta=True)

# 2. Layer Grad-CAM for a Convolutional Neural Network (e.g., ResNet layer4)
gradcam = LayerGradCam(cnn_model, cnn_model.layer4[-1])
spatial_attr = gradcam.attribute(image_tensor, target=predicted_class,
                                 relu_attributions=True)   # ReLU as in the Grad-CAM paper
# Upsample the coarse map to image resolution for overlay
heatmap = LayerAttribution.interpolate(spatial_attr, image_tensor.shape[-2:])
```

---

## 🤖 Part 3: Transformers, GenAI & LLMs

### 3A. Token, Context & Attention Attribution

| Method / Tool | Best Paired With | What It Reveals |
| :--- | :--- | :--- |
| **Inseq** | Hugging Face decoder-only & encoder-decoder models | Token-level attribution during autoregressive generation (gradient methods such as Integrated Gradients, attention, and perturbation methods; supports contrastive attribution targets). |
| **Captum `LLMAttribution` / `LLMGradientAttribution`** | Hugging Face causal LMs (Captum ≥ 0.7) | Attributes a generated target string to prompt tokens or template segments using Feature Ablation, Shapley sampling, or Layer Integrated Gradients. |
| **ICX360 (IBM)** | LLMs & RAG pipelines (black-box or white-box) | Open-source toolkit (2025) explaining an LLM's output in terms of its input context—which prompt spans, documents, or retrieved chunks drove the response; includes contrastive explanations. |
| **Attention Rollout & Flow** | BERT, RoBERTa, ViT, Encoder-Decoders | Estimates how token information mixes across self-attention layers and residual connections. Still attention-based: indicative, not causal. |
| **BertViz** | Encoder & Decoder Transformers | Interactive head-by-head and layer-by-layer attention visualization (`head_view`, `model_view`, `neuron_view`). A debugging/visual aid, not an explanation by itself. |
| **Logit Lens / Tuned Lens** | Decoder-only LLMs (`TransformerLens`, `tuned-lens`) | Decodes intermediate residual-stream states into vocabulary space to see how the prediction forms layer by layer. |

> **LLM self-explanations are not explanations.** A model's chain-of-thought or "here's why I said that" text is generated output and may not reflect the computation that produced the answer. Treat it as a claim to verify, not as evidence.

---

### 3B. Mechanistic Interpretability & Activation Steering
*Opening up the internal circuits and superposition geometry of large language models. Requires access to weights and activations (open-weight models).*

| Method / Tool | Best Paired With | How It Works |
| :--- | :--- | :--- |
| **Sparse Autoencoders (SAEs)** | Open-weight LLMs (`SAELens`, `Sparsify`; pre-trained SAEs such as Gemma Scope) | Decomposes dense, polysemantic MLP/residual activations into a larger set of sparse features, many of which are human-interpretable. **Caveats:** features are not guaranteed to be monosemantic or complete, reconstruction error leaves unexplained variance, and feature labels are themselves (often auto-generated) hypotheses. On several downstream tasks (e.g. probing for harmful intent), SAE-based methods have **not** beaten simple linear probes—benchmark against a probe baseline. |
| **Activation Patching / Causal Tracing** | GPT-style Transformers (`TransformerLens`, `NNsight`, `pyvene`) | Swaps hidden activations between clean and corrupted runs to localize which layers/heads/positions **causally** affect a fact or behavior. Results depend on how the corrupted input is built. |
| **Circuit Tracing (Attribution Graphs)** | Supported open-weight models (`circuit-tracer`, explored on Neuronpedia) | Uses a trained replacement model (transcoders) to build a graph of features and their influence on a specific output—a *partial* picture of the computation for that prompt. Open-sourced by Anthropic with Decode Research in May 2025. |
| **Linear Probes** | Any model with activation access | Trains a simple classifier on hidden states to test whether a concept (e.g. truthfulness, sentiment) is linearly decodable. Shows information is *present*, not that the model *uses* it. Cheap and strong baseline. |
| **Activation Steering** | Open-weight LLMs (`NNsight`, `TransformerLens`, `repeng`) | Adds a direction (e.g. a difference of mean activations, or an SAE feature) to the residual stream to test whether a concept causally changes behavior. Useful as an intervention test of an interpretation. |

---

### 3C. Production LLM Observability & Trace Evals
*When explaining multi-step RAG and Agentic pipelines in production. Note these give **process transparency** (what was retrieved, which tools ran) rather than model-internal explanations.*

| Tool | Focus Area | Why It Matters |
| :--- | :--- | :--- |
| **Arize Phoenix** | Open-source, OpenTelemetry/OpenInference-based tracing & RAG evals | Traces retrieval relevance, groundedness/hallucination checks, and tool-call execution step-by-step. |
| **Langfuse** (open source) / **Braintrust** (commercial) | Production LLM trace scoring & regression evals | Links prompt versions, retrieved chunks, and automated LLM-as-a-judge scores for auditability. Validate judge scores against human labels before relying on them. |

---

## ✅ Evaluating Your Explanations

Explanations are models too—test them before you trust them.

| Check | What It Tests | How |
| :--- | :--- | :--- |
| **Sanity checks** ([Adebayo et al., 2018](https://arxiv.org/abs/1810.03292)) | Does the explanation depend on the model at all? | Randomize model weights (or labels); if the saliency map barely changes, it is showing edges in the input, not model reasoning. |
| **Faithfulness / deletion & insertion** | Do top-attributed features actually drive the prediction? | Remove (or add) features in attribution order and plot the score curve; compare against random ordering. |
| **Stability / robustness** | Do near-identical inputs get near-identical explanations? | Re-run with different seeds and small input perturbations (critical for LIME, KernelSHAP, SmoothGrad). |
| **Method agreement** | Is the story consistent across methods? | Compare SHAP vs. permutation vs. ALE (tabular) or IG vs. occlusion (deep). Disagreement is a finding worth investigating. |
| **Human usefulness** | Does it help the actual audience decide better? | Small user studies or task-based evaluation with the intended stakeholders. |

`Quantus` (PyTorch/TF) and `OpenXAI` package many of these metrics.

---

## ⚠️ Practitioner Pitfalls & Rules of Thumb

1. **Garbage In, Garbage Out Still Rules:** No XAI library can rescue leaky features, mislabeled targets, or poorly engineered domain variables. Spend your freed-up AI coding time on EDA and feature engineering first. (Conversely, XAI is one of the best tools for *finding* leakage—an implausibly dominant feature is a red flag.)
2. **Know Which Data You're Explaining:** Compute global summaries (SHAP, Permutation Importance, PDP/ALE) on a **held-out validation/test set** to see behavior on unseen data. Training-set explanations describe what the model learned, including what it memorized; comparing the two is a useful overfitting check.
3. **Beware Correlated Features:**
   - Standard **PDP** breaks when features are correlated—use **ALE** instead.
   - **Permutation Importance** splits credit between correlated features and evaluates the model on unrealistic rows. Consider permuting correlated groups together (cluster features first).
   - **TreeSHAP** has two modes. `feature_perturbation="interventional"` (chosen by the default `"auto"` setting, shap ≥ 0.47, when you pass background data) breaks feature dependence and is *true to the model*. `"tree_path_dependent"` (no background data) uses the training-data proportions stored in each tree's splits; it only approximates a conditional, *true to the data* explanation. The two can disagree sharply on correlated features—choose deliberately and state which one you used.
4. **Attention $\neq$ Explanation:** High attention weights on a token do not prove that token caused the output ([Jain & Wallace, 2019](https://arxiv.org/abs/1902.10186); see also [Wiegreffe & Pinter, 2019](https://arxiv.org/abs/1908.04626)). Prefer gradient- or perturbation-based attribution (Integrated Gradients, Inseq, Captum `LLMAttribution`).
5. **Explanations Are Not Causal Claims About the World:** SHAP/IG describe the model's behavior. Saying "income *causes* approval" from a SHAP plot requires causal inference, not XAI.
6. **Explanations Can Be Gamed:** LIME and KernelSHAP can be fooled by models that detect their perturbed inputs ([Slack et al., 2020](https://arxiv.org/abs/1911.02508)). Don't treat a clean post-hoc explanation as proof a model is fair.
7. **Match the Explanation to the Audience:**
   - **Regulators / Risk Committees:** Glass-box models (EBM, Logistic Regression, monotonic GBMs) + global monotonicity checks + documented evaluation of explanations.
   - **End Users / Customers:** Actionable counterfactuals (*"Increase savings buffer by $X"*) and plain-language reason codes.
   - **Data Scientists / ML Engineers:** SHAP beeswarms, error slice analysis, Integrated Gradients, and activation traces.

---

## ⚖️ Regulatory Context

*Not legal advice—check requirements with your compliance team.*

*Status as of December 2026.*

- **EU AI Act:** high-risk systems must be transparent enough for deployers to interpret their output (Art. 13), and people affected by decisions from high-risk (Annex III) systems get a right to an explanation (Art. 86). The 2026 *Digital Omnibus on AI* postponed high-risk obligations: **2 December 2027** for stand-alone Annex III systems and **2 August 2028** for AI embedded in products regulated under Annex I (originally August 2026 / 2027).
- **GDPR (EU/UK):** Art. 22 limits solely automated decisions with legal or similarly significant effects; Arts. 13–15 require "meaningful information about the logic involved". In *Dun & Bradstreet Austria* ([CJEU, C-203/22](https://curia.europa.eu/jcms/upload/docs/application/pdf/2025-02/cp250022en.pdf), Feb 2025) the Court held this means explaining the procedure and principles actually applied so the person can understand and challenge the decision—handing over the algorithm is not enough, and showing how different inputs would have changed the result may be appropriate (i.e. counterfactual-style explanations).
- **US credit (ECOA / Regulation B):** lenders must give the specific principal reasons for an adverse action, whatever model they use. *Note:* the CFPB's 2022 and 2023 circulars applying this to complex/AI models were **withdrawn in May 2025**, but the underlying statutory and Regulation B requirement still stands.
- **Model risk management:** US banking regulators replaced SR 11-7 with **[SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) / OCC Bulletin 2026-13** (April 2026)—a more principles-based, risk-tailored framework. Together with the NIST AI RMF, it still expects documented understanding and validation of material models, including vendor models.
- **APAC (New Zealand, Australia & India):** regional regimes focus on algorithmic transparency, human oversight and lawful data handling. Most AI-specific guidance here is voluntary; privacy law is binding.
  - **New Zealand:** the **[Algorithm Charter for Aotearoa New Zealand](https://data.govt.nz/toolkit/data-ethics/government-algorithm-transparency-and-accountability/algorithm-charter)** (2020) is a voluntary commitment for **government agencies** that sign it, covering transparency, explaining the role of humans in algorithm-informed decisions, and impact assessment. Supported by the **[Public Service AI Framework](https://www.digital.govt.nz/assets/Documents/Public-Service-Artifical-Intelligence-Framework.pdf)**; the **Privacy Act 2020** applies to all organisations.
  - **Australia:** the **[Guidance for AI Adoption (GfAA)](https://www.industry.gov.au/publications/guidance-for-ai-adoption)** (National AI Centre, October 2025) condenses the 2024 Voluntary AI Safety Standard's 10 guardrails into **6 essential practices**, including transparency and maintaining human control. It is **non-binding** guidance.
  - **India:** the **Digital Personal Data Protection (DPDP) Act 2023 & Rules 2025** (notified 13 November 2025) apply to all processing of digital personal data, AI included—they are not AI-specific. Phased roll-out: consent-manager registration from **13 November 2026**; the core obligations—itemised notices, consent, security safeguards and breach reporting—from **13 May 2027**.

---

## 📚 Foundational Books, Papers & Toolkits

* 📖 **Book:** [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) — Christoph Molnar (The essential practitioner handbook)
* 📄 **Key Papers:**
  - SHAP — [Lundberg & Lee, 2017](https://arxiv.org/abs/1705.07874); TreeSHAP — [Lundberg et al., 2020](https://www.nature.com/articles/s42256-019-0138-9)
  - LIME — [Ribeiro et al., 2016](https://arxiv.org/abs/1602.04938); Anchors — [Ribeiro et al., 2018](https://ojs.aaai.org/index.php/AAAI/article/view/11491)
  - ALE — [Apley & Zhu, 2020](https://arxiv.org/abs/1612.08468)
  - Integrated Gradients — [Sundararajan et al., 2017](https://arxiv.org/abs/1703.01365); DeepLIFT — [Shrikumar et al., 2017](https://arxiv.org/abs/1704.02685); SmoothGrad — [Smilkov et al., 2017](https://arxiv.org/abs/1706.03825)
  - Grad-CAM — [Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391); TCAV — [Kim et al., 2018](https://arxiv.org/abs/1711.11279)
  - Attention Rollout/Flow — [Abnar & Zuidema, 2020](https://arxiv.org/abs/2005.00928); Transformer attribution — [Chefer et al., 2021](https://arxiv.org/abs/2012.09838)
  - "Stop explaining black box models…" — [Rudin, 2019](https://arxiv.org/abs/1811.10154)
  - Concept Bottleneck Models — [Koh et al., 2020](https://arxiv.org/abs/2007.04612); ProtoPNet — [Chen et al., 2019](https://arxiv.org/abs/1806.10574)
  - Influence Functions — [Koh & Liang, 2017](https://arxiv.org/abs/1703.04730); TracIn — [Pruthi et al., 2020](https://arxiv.org/abs/2002.08484); TRAK — [Park et al., 2023](https://arxiv.org/abs/2303.14186); Data Shapley — [Ghorbani & Zou, 2019](https://arxiv.org/abs/1904.02868)
  - Fooling LIME/SHAP — [Slack et al., 2020](https://arxiv.org/abs/1911.02508); SAEs vs. probes — [Kantamneni et al., 2025](https://arxiv.org/abs/2502.16681)
  - Circuit tracing — [Anthropic, 2025](https://www.anthropic.com/research/open-source-circuit-tracing); ICX360 — [Wei et al., 2025](https://arxiv.org/abs/2511.10879)
* 🛠️ **Tabular & General XAI:** [SHAP](https://github.com/shap/shap) | [InterpretML](https://github.com/interpretml/interpret) | [Alibi Explain](https://github.com/SeldonIO/alibi) (BSL licence) | [DiCE Counterfactuals](https://github.com/interpretml/DiCE) | [imodels](https://github.com/csinva/imodels) | [shapiq](https://github.com/mmschlk/shapiq) | [Effector (ALE)](https://github.com/givasile/effector)
* 🔥 **PyTorch & Vision XAI:** [Captum](https://captum.ai/) | [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) | [Zennit](https://github.com/chr5tphr/zennit) | [Quantus (XAI Evaluation)](https://github.com/understandable-machine-intelligence-lab/Quantus)
* 🤖 **Transformers & Mechanistic Interpretability:** [Inseq](https://github.com/inseq-team/inseq) | [BertViz](https://github.com/jessevig/bertviz) | [ICX360](https://github.com/IBM/ICX360) | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | [SAELens](https://github.com/decoderesearch/SAELens) | [NNsight](https://nnsight.net/) | [pyvene](https://github.com/stanfordnlp/pyvene) | [Neuronpedia](https://www.neuronpedia.org/)

---

*Curated by **Smita Agrawal** — Senior Data Scientist & AI Practitioner. Feel free to fork, star, or open a PR with your favorite XAI workflows!*
