<div align="center">

# AI Engineering Mathematics Mastery

### From first principles to production-grade AI, machine learning and LLM engineering

Learn the mathematics behind modern AI systems — understand the equations, derive them, solve them, implement them, and know when they break.

![Interview Q&A](https://img.shields.io/badge/Interview_Q%26A-250-2563EB?style=flat-square)
![Formula entries](https://img.shields.io/badge/Formula_entries-201-0D9488?style=flat-square)
![Solved numericals](https://img.shields.io/badge/Solved_numericals-240-7C3AED?style=flat-square)
![Python labs](https://img.shields.io/badge/Python_labs-8-F59E0B?style=flat-square)

[Start learning](#start-here) · [Learning roadmap](#learning-roadmap) · [Curriculum](#complete-curriculum) · [Practice problems](#numerical-problem-index) · [Contributing](#contributing)

**Curated for aspiring AI engineers, ML practitioners, LLM developers, inference engineers and technical interview preparation.**

<sub>Part of <a href="https://theinferenceai.tech">The Inference AI.tech</a> learning initiative.</sub>

</div>

---

## Why this repository?

Modern AI engineering is more than using APIs or calling a model. An engineer needs to reason about the mathematical operations inside neural networks, diagnose numerical failures, estimate memory and computational costs, and validate model quality.

This repository connects **mathematical fundamentals** with **practical AI engineering decisions**.

- **Understand:** build intuition from vectors, derivatives, probability and statistics.
- **Derive:** reproduce the most important equations rather than memorizing them.
- **Solve:** practice 240 worked numerical problems across the two resources.
- **Implement:** experiment with compact, executable NumPy reference implementations.
- **Engineer:** reason about attention, quantization, KV caches, hardware bottlenecks and model evaluation.

> You do not need to be a mathematician to start. You do need to practice, question assumptions and learn how to validate your answers.

## Table of contents

- [Start here](#start-here)
- [What is included](#what-is-included)
- [Learning roadmap](#learning-roadmap)
- [Complete curriculum](#complete-curriculum)
- [Numerical problem index](#numerical-problem-index)
- [How mathematics connects to modern AI](#how-mathematics-connects-to-modern-ai)
- [Example: attention by hand](#example-attention-by-hand)
- [Hands-on implementation labs](#hands-on-implementation-labs)
- [Study plans](#study-plans)
- [Interview readiness checklist](#interview-readiness-checklist)
- [Quality and limitations](#quality-and-limitations)
- [Project roadmap](#project-roadmap)
- [Contributing](#contributing)
- [Repository structure](#repository-structure)
- [Support the project](#support-the-project)

## Start here

| Your goal | Start with | Then |
|---|---|---|
| Learn mathematics from scratch | [Foundation map and notation](AI_Engineering_Mathematics_Master_Handbook.md#1-foundation-map) | [Linear algebra problems 001–040](AI_Engineering_200_Solved_Numerical_Problems.md#p001) |
| Prepare for ML / AI interviews | [250 conceptual Q&A](AI_Engineering_Mathematics_Master_Handbook.md#2-the-200-core-interview-facts--questions-and-answers) | [Senior engineering scenarios](AI_Engineering_Mathematics_Master_Handbook.md#7-senior-level-ai-engineering-scenarios--model-answers) |
| Revise mathematics quickly | [201 formula entries](AI_Engineering_Mathematics_Master_Handbook.md#4-separate-formula-only-bank--201-must-remember-entries) | [Formula-to-problem index](AI_Engineering_200_Solved_Numerical_Problems.md#formula-to-problem-index) |
| Practice calculations | [200-problem numerical workbook](AI_Engineering_200_Solved_Numerical_Problems.md) | [Whiteboard derivations](AI_Engineering_Mathematics_Master_Handbook.md#5-whiteboard-derivations-and-end-to-end-mathematical-understanding) |
| Understand LLM training and inference | [LLM mathematics and systems Q&A](AI_Engineering_Mathematics_Master_Handbook.md#numerics-attention-and-systems-mathematics) | [Post-training and production numericals 181–200](AI_Engineering_200_Solved_Numerical_Problems.md#p181) |

The two Markdown resources are independent and can be read directly on GitHub, downloaded for offline study, or opened in a math-capable Markdown editor.

## What is included

| Resource | Contents |
|---|---|
| [Mathematics Master Handbook](AI_Engineering_Mathematics_Master_Handbook.md) | 250 answered conceptual questions, 201 formula entries, 15 mathematical derivations, 40 solved numerical problems, 15 senior engineering scenarios and 8 NumPy implementation labs |
| [200 Solved Numerical Problems](AI_Engineering_200_Solved_Numerical_Problems.md) | 200 step-by-step worked problems, practical interview takeaways and a linked index covering all 201 numbered handbook formula entries |

**Combined practice:** 240 worked numericals, 250 conceptual Q&A, 201 formula entries, 15 derivations, 15 solved production scenarios and 8 reference labs.

Counts refer to the two existing documents; formula entries may group multiple related identities.

## Learning roadmap

The learning path deliberately builds prerequisites before introducing advanced architectures and systems.

```mermaid
flowchart TD
    A["01 · Mathematical Foundations<br/>Notation, functions, exponents, logarithms"] --> B["02 · Linear Algebra<br/>Vectors, matrices, norms, basis and rank"]
    B --> C["03 · Spectral Mathematics<br/>Eigenvalues, SVD, projections, conditioning"]
    A --> D["04 · Calculus<br/>Derivatives, gradients, Jacobians, Hessians"]
    D --> E["05 · Optimization<br/>Gradient descent, AdamW, convexity, constraints"]
    A --> F["06 · Probability & Statistics<br/>Distributions, covariance, Bayes and evaluation"]
    C --> G["07 · PCA & Regression<br/>Compression, least squares and regularization"]
    E --> G
    F --> G
    G --> H["08 · Deep Learning Mathematics<br/>Activations, normalization and backpropagation"]
    C --> H
    E --> H
    F --> H
    H --> I["09 · Transformer & LLM Mathematics<br/>Attention, RoPE, entropy, preference objectives"]
    I --> J["10 · Production AI Engineering<br/>Quantization, KV cache, FLOPs, latency and bandwidth"]
    J --> K["Apply · Derive · Implement · Debug"]
    classDef foundation fill:#E8F0FE,stroke:#2563EB,color:#172554
    classDef intermediate fill:#E0F2F1,stroke:#0D9488,color:#134E4A
    classDef advanced fill:#F3E8FF,stroke:#7C3AED,color:#3B0764
    class A,B,D,F foundation
    class C,E,G,H intermediate
    class I,J,K advanced
```

### Milestones

| Level | You should be able to… |
|---|---|
| Foundation | Read notation, compute vector and matrix operations, and explain derivatives and probability. |
| Intermediate | Solve linear systems, regressions, projections, PCA and optimization problems. |
| Advanced | Derive neural-network gradients, softmax, attention and information-theoretic losses. |
| Production | Estimate memory and FLOPs, reason about numerical precision, validate model outputs and diagnose bottlenecks. |

## Complete curriculum

Use the handbook for intuition, formulas and answers; use the numerical workbook for deliberate practice.

| Track | Topics | Handbook | Practice |
|---|---|---|---|
| 01 · Fundamentals | Mathematical notation, exponentials, logs, summations, functions | [Foundation map](AI_Engineering_Mathematics_Master_Handbook.md#1-foundation-map) | [001](AI_Engineering_200_Solved_Numerical_Problems.md#p001) |
| 02 · Linear algebra | Norms, dot product, cosine similarity, vector spaces, basis, rank, determinants, elimination | [Q1–40](AI_Engineering_Mathematics_Master_Handbook.md#linear-algebra-140) | [001–040](AI_Engineering_200_Solved_Numerical_Problems.md#p001) |
| 03 · Advanced algebra | Eigenvalues, orthogonality, Gram–Schmidt, SVD, QR, conditioning, projections and pseudoinverse | [Q41–65](AI_Engineering_Mathematics_Master_Handbook.md#advanced-linear-algebra-4165) | [001–040](AI_Engineering_200_Solved_Numerical_Problems.md#p001) |
| 04 · Calculus | Chain rule, partial derivatives, Jacobians, Hessians, Taylor series and matrix differentiation | [Q66–95](AI_Engineering_Mathematics_Master_Handbook.md#calculus-6695) | [041–071](AI_Engineering_200_Solved_Numerical_Problems.md#p041) |
| 05 · Optimization | GD, SGD, momentum, AdamW, clipping, convexity, Newton, KKT, regularization and regression | [Q96–120](AI_Engineering_Mathematics_Master_Handbook.md#optimization-and-regression-96120) | [072–100](AI_Engineering_200_Solved_Numerical_Problems.md#p072) |
| 06 · Probability and statistics | Distributions, likelihood, Bayes, covariance, expectation, confidence intervals and uncertainty | [Q121–150](AI_Engineering_Mathematics_Master_Handbook.md#statistics-and-probability-121150) | [101–136](AI_Engineering_200_Solved_Numerical_Problems.md#p101) |
| 07 · PCA and spectral learning | Covariance matrices, principal components, explained variance, low-rank compression, whitening | [Q151–175](AI_Engineering_Mathematics_Master_Handbook.md#pca-projections-and-spectral-learning-151175) | [137–150](AI_Engineering_200_Solved_Numerical_Problems.md#p137) |
| 08 · Neural networks and information theory | Activations, backpropagation, LayerNorm, RMSNorm, entropy, KL divergence and contrastive learning | [Q176–200](AI_Engineering_Mathematics_Master_Handbook.md#advanced-ml-and-llm-mathematics-176200) | [151–180](AI_Engineering_200_Solved_Numerical_Problems.md#p151) |
| 09 · Advanced AI engineering | Matrix derivatives, robust evaluation, SFT, DPO, distillation, LoRA and numerical precision | [Q201–250](AI_Engineering_Mathematics_Master_Handbook.md#3-fifty-additional-senior-level-interview-gaps--questions-201250) | [181–200](AI_Engineering_200_Solved_Numerical_Problems.md#p181) |
| 10 · Production systems | Stable attention, INT8 quantization, KV-cache capacity, CPU/NPU trade-offs and latency | [15 scenarios](AI_Engineering_Mathematics_Master_Handbook.md#7-senior-level-ai-engineering-scenarios--model-answers) | [181–200](AI_Engineering_200_Solved_Numerical_Problems.md#p181) |

### Essential derivations

- [Projection and ordinary least squares](AI_Engineering_Mathematics_Master_Handbook.md#d02--projection-onto-an-arbitrary-subspace-and-ols)
- [PCA objective from eigenvectors](AI_Engineering_Mathematics_Master_Handbook.md#d03--spectral-theorem-intuition-and-pca-objective)
- [Gradient of matrix multiplication](AI_Engineering_Mathematics_Master_Handbook.md#d06--gradient-of-matrix-multiplication)
- [Softmax Jacobian and cross-entropy gradient](AI_Engineering_Mathematics_Master_Handbook.md#d07--softmax-jacobian-and-cross-entropy-gradient)
- [Gradient descent stability from eigenvalues](AI_Engineering_Mathematics_Master_Handbook.md#d11--gradient-descent-stability-from-eigenvalues)
- [Stable blockwise softmax and attention](AI_Engineering_Mathematics_Master_Handbook.md#d13--stable-blockwise-softmax-and-attention)
- [RoPE and relative positions](AI_Engineering_Mathematics_Master_Handbook.md#d15--rope-and-relative-positions)

For the full list of 15 derivations, see [the whiteboard section](AI_Engineering_Mathematics_Master_Handbook.md#5-whiteboard-derivations-and-end-to-end-mathematical-understanding).

## Numerical problem index

The separate workbook provides a progressive set of 200 exercises. Every problem includes its formula reference, worked calculations, final answer and a practical interpretation.

| Problems | Topic | Count |
|---|---|---:|
| [001–040](AI_Engineering_200_Solved_Numerical_Problems.md#p001) | Vectors, matrices and decompositions | 40 |
| [041–071](AI_Engineering_200_Solved_Numerical_Problems.md#p041) | Calculus and matrix differentiation | 31 |
| [072–100](AI_Engineering_200_Solved_Numerical_Problems.md#p072) | Optimization and regression | 29 |
| [101–136](AI_Engineering_200_Solved_Numerical_Problems.md#p101) | Probability and statistics | 36 |
| [137–150](AI_Engineering_200_Solved_Numerical_Problems.md#p137) | PCA, SVD and dimensionality reduction | 14 |
| [151–180](AI_Engineering_200_Solved_Numerical_Problems.md#p151) | Neural networks, Transformers and information theory | 30 |
| [181–200](AI_Engineering_200_Solved_Numerical_Problems.md#p181) | Post-training, quantization and inference systems | 20 |
| **Total** | **Numerical workbook** | **200** |

Want a question for a particular formula? Open the [201-entry formula-to-problem cross-index](AI_Engineering_200_Solved_Numerical_Problems.md#formula-to-problem-index).

The handbook also includes [40 additional fully worked exercises](AI_Engineering_Mathematics_Master_Handbook.md#6-fully-worked-problems-basic-to-production-level).

## How mathematics connects to modern AI

### 1. The model-training loop

```mermaid
flowchart LR
    X["Data<br/>Vectors and matrices"] --> F["Forward pass<br/>Matrix multiplication + activations"]
    F --> P["Predictions<br/>Probability distributions"]
    P --> L["Loss<br/>Cross-entropy or regression error"]
    Y["Targets"] --> L
    L --> G["Backpropagation<br/>Chain rule and gradients"]
    G --> U["Optimizer<br/>SGD / AdamW"]
    U --> W["Updated weights"]
    W --> F
```

| Math concept | Where it appears |
|---|---|
| Dot product and cosine | Retrieval and embedding similarity |
| Matrix multiplication | Linear layers, projections and attention |
| Chain rule and gradients | Backpropagation and training |
| Covariance and eigendecomposition | PCA, feature analysis and compression |
| Probability and information theory | Token prediction, cross-entropy, distillation and DPO |
| Numerical analysis | Low-precision execution, stability and accumulation |
| Performance modeling | CPU/NPU allocation, bandwidth, throughput and memory |

### 2. Scaled dot-product attention

```mermaid
flowchart TD
    X["Token representations X"] --> Q["Q = X WQ"]
    X --> K["K = X WK"]
    X --> V["V = X WV"]
    Q --> S["Scores QK transpose / sqrt(dk)"]
    K --> S
    M["Causal / padding mask"] --> A["Masked scores"]
    S --> A
    A --> P["Softmax over key positions"]
    P --> O["Weighted sum"]
    V --> O
    O --> Z["Contextualized output"]
```

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
$$

Linear algebra determines the projections and dot products. Probability normalizes the attention scores. Calculus determines how these operations learn. Numerical analysis determines how reliably they execute.

### 3. Production inference: math meets hardware

```mermaid
flowchart LR
    R["Incoming requests"] --> S["Scheduling & batching"]
    S --> P["Prefill<br/>Process input tokens"]
    P --> D["Autoregressive decode<br/>Generate next token"]
    D --> O["Stream response"]
    D --> D
    K["KV cache<br/>Capacity and reuse"] --> D
    W["Model weights<br/>Precision and packing"] --> P
    W --> D
    H["CPU / NPU / accelerator<br/>Compute + memory bandwidth"] --> D
```

For a homogeneous decoder KV cache, an idealized storage estimate is:

$$
M_{KV}=2BTLh_{KV}d_hb
$$

where B is batch size, T cached tokens per sequence, L layers, hKV key/value heads, dh head dimension and b bytes per element. Actual memory also includes weights, activations, scheduler overhead and allocator behavior.

Compute throughput is bounded under a simple roofline model by:

$$
P \leq \min(P_{peak},\ BW\times I)
$$

where I is arithmetic intensity (FLOPs per byte transferred). These are analytical models rather than measured hardware guarantees.

See [KV-cache problems](AI_Engineering_200_Solved_Numerical_Problems.md#p191) and [CPU/NPU and inference questions](AI_Engineering_Mathematics_Master_Handbook.md#numerics-attention-and-systems-mathematics).

## Example: attention by hand

Given one query q = (1, 0), two keys k₁ = (1, 0), k₂ = (0, 1), and scalar values v₁ = 2, v₂ = 4, with key dimension dₖ = 2:

1. Calculate unscaled dot products: (1, 0).
2. Scale: (1/√2, 0).
3. Normalize by softmax: approximately (0.66976, 0.33024).
4. Weighted sum: 0.66976 × 2 + 0.33024 × 4 ≈ **2.66048**.

The same operation generalizes to matrix batches and multi-head attention. For causal decoding, masked positions must contribute zero probability.

```python
import numpy as np

q = np.array([1.0, 0.0])
K = np.array([[1.0, 0.0], [0.0, 1.0]])
V = np.array([2.0, 4.0])

scores = K @ q / np.sqrt(q.size)
weights = np.exp(scores - scores.max())
weights /= weights.sum()

output = weights @ V
assert np.isclose(weights.sum(), 1.0)
assert np.isclose(output, 2.6604769, atol=1e-6)
print(output)
```

This compact reference is intended for learning, not optimized attention execution.

For a deeper exercise, solve [causal attention over two tokens](AI_Engineering_200_Solved_Numerical_Problems.md#p170) and [online softmax block updates](AI_Engineering_200_Solved_Numerical_Problems.md#p189).

## Hands-on implementation labs

The handbook contains eight runnable NumPy laboratories:

| Lab | What to verify |
|---|---|
| Orthogonal projection | Residual is orthogonal to the chosen subspace. |
| PCA | SVD-based reconstruction and variance. |
| Gradient checking | Analytic gradient matches finite differences at reasonable step size. |
| Softmax and cross-entropy | Stable value and gradient. |
| Online attention | Blockwise result matches a full reference. |
| Quantization | Round-trip errors and clipping. |
| Gradient descent | Convergence on an SPD quadratic. |
| Streaming variance | Welford update agrees with reference sample variance. |

To run them, copy the [reference lab suite](AI_Engineering_Mathematics_Master_Handbook.md#reference-lab-suite-eight-independent-assertions) into a Python file such as `labs.py`.

```bash
python -m pip install numpy
python labs.py
```

No GPU is necessary for these small educational exercises. Larger-scale GPU, CPU and NPU benchmarking is a suggested project extension, not part of the current tested lab suite.

## Study plans

<details>
<summary><strong>2-hour accelerated revision</strong></summary>

| Time | Focus |
|---|---|
| 0–40 min | Vectors, matrices, norms, rank and eigenvalues |
| 40–80 min | Gradients, chain rule, Hessian and optimization |
| 80–110 min | Statistics, covariance, PCA and SVD |
| 110–120 min | Formula recall and interview traps |

Use this schedule to refresh the concepts. It is not enough to master the entire repository.

</details>

<details open>
<summary><strong>15-day numerical practice plan</strong></summary>

| Days | Assignment |
|---|---|
| 1–3 | Problems 001–040: linear algebra |
| 4–5 | Problems 041–071: calculus |
| 6–7 | Problems 072–100: optimization |
| 8–10 | Problems 101–136: statistics and probability |
| 11 | Problems 137–150: PCA and SVD |
| 12–13 | Problems 151–180: neural networks and attention |
| 14–15 | Problems 181–200: production and post-training |

For each problem, solve it without looking at the answer, check each intermediate step, and record the mistake if you get it wrong.

</details>

<details>
<summary><strong>30-day deep mastery plan</strong></summary>

| Days | Objective |
|---|---|
| 1–4 | Mathematical foundations, vector spaces, geometry, matrix operations |
| 5–7 | Eigenvalues, SVD, PCA, projections and numerical conditioning |
| 8–11 | Single- and multivariable calculus, matrix derivatives and autodiff |
| 12–15 | Optimization, regression and constrained objectives |
| 16–19 | Probability, statistics, MLE/MAP and reliable evaluation |
| 20–23 | Neural networks, Transformers, normalization and information theory |
| 24–27 | Quantization, precision, memory, attention kernels and inference |
| 28–30 | Whiteboard mock interviews, reference implementations and case studies |

Finish all workbook exercises and complete the handbook's [revision checklist](AI_Engineering_Mathematics_Master_Handbook.md#9-revision-checklist--progressively-test-yourself).

</details>

## Interview readiness checklist

Progress from factual recall to engineering reasoning. A formula is genuinely understood when you can state its assumptions, derive it, compute with it and explain failure cases.

- [ ] Explain why orthogonality does not imply statistical independence.
- [ ] Derive cosine similarity and the PCA objective.
- [ ] Solve linear regression without relying on a matrix inverse.
- [ ] Calculate a gradient, a Jacobian and a Hessian and verify their shapes.
- [ ] Derive the softmax–cross-entropy gradient.
- [ ] Explain gradient descent stability for a quadratic objective.
- [ ] Explain the differences between sample variance, covariance and correlation.
- [ ] Compute information-theoretic losses and understand their domains.
- [ ] Derive scaled attention and explain the role of the causal mask.
- [ ] Calculate memory usage for a decoder KV cache and a LoRA adapter.
- [ ] Explain rounding, clipping, overflow, underflow and accumulator precision.
- [ ] Separate ideal compute/bandwidth bounds from actual measured latency.
- [ ] Design a paired evaluation with uncertainty estimates and leakage prevention.

## Quality and limitations

The material uses mathematical definitions, transparent assumptions, explicit intermediate calculations and illustrative AI engineering examples.

- The handbook's eight NumPy labs were executed successfully.
- The numerical workbook contains 200 unique numbered exercises and a cross-index for all 201 numbered formula entries. Its generation involved 134 evaluated computational expressions and 67 independent numerical assertions.
- Verification covers these checks and selected calculations; it is not a formal proof of every result. Hardware examples are synthetic calculations, not claims of measured CPU/NPU performance.
- The repository supports interview preparation and continuous learning. It does not guarantee a job offer, compensation, seniority level or mastery of every AI research topic.

Questions, corrections and reproducible counterexamples are welcome.

## Project roadmap

The first release focuses on the two completed mathematics resources. The remaining items are optional future improvements, not content already included.

- [x] Comprehensive mathematics handbook
- [x] 250 answered conceptual interview questions
- [x] Separate 201-entry formula reference
- [x] 240 worked numerical problems across two documents
- [x] Linked numerical problem cross-index
- [x] Whiteboard derivations and reference implementation labs
- [ ] Standalone, automated Python test suite and notebook examples
- [ ] Visual notebooks for gradient descent, PCA and attention
- [ ] Extended probability, statistical learning and research-math exercises
- [ ] Hardware-specific CPU/NPU performance case studies with reproducible benchmarks
- [ ] Topic-based quizzes and spaced-repetition study cards

## Contributing

Help make the material more accurate and useful. Contributions can include mathematical corrections, new original problems, clearer diagrams, or small reproducible reference implementations.

A useful contribution should include:

1. The affected document and problem, formula or question number.
2. A precise description of the issue or proposed improvement.
3. A mathematically justified correction, including assumptions and units.
4. A small numerical check or test when applicable.
5. An authoritative source for nontrivial externally derived claims.

Keep examples original or appropriately licensed; avoid copying interview questions, proprietary company material or course content verbatim. Do not disclose confidential employer data. New exercises should include the problem, formula, step-by-step solution, final answer and a common failure mode.

> Repository maintainers should choose and add an appropriate license before inviting reuse or accepting external contributions under explicit license terms.

## Repository structure

```text
AI-Engineering-Mathematics-Mastery/
├── README.md
├── AI_Engineering_Mathematics_Master_Handbook.md
└── AI_Engineering_200_Solved_Numerical_Problems.md
```

The current release consists of these three Markdown files.

## Support the project

If this resource helps you understand AI mathematics, solve unfamiliar problems, or prepare for technical interviews, consider **starring the repository** and sharing it with another learner.

A star helps other developers discover useful resources; feedback, corrections and original contributions improve the material for everyone.

<div align="center">

**Learn the mathematics. Build the intuition. Engineer with confidence.**

[Back to top](#ai-engineering-mathematics-mastery)

</div>
