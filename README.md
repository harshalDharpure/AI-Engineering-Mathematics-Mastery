# AI Engineering Mathematics Mastery

A handbook and worked-problem workbook for the mathematics behind machine learning and LLMs. Trace a formula from its assumptions to a calculation, verify it in NumPy, and use it to reason about attention, quantization, or inference memory.

[![Worked problems](https://img.shields.io/badge/worked_problems-240-166B60)](#numerical-problem-index)
[![Formula entries](https://img.shields.io/badge/formula_entries-201-245BA4)](AI_Engineering_Mathematics_Master_Handbook.md#4-separate-formula-only-bank--201-must-remember-entries)
[![NumPy labs](https://img.shields.io/badge/NumPy_labs-8-4051A5)](#numpy-labs)
[![Content license](https://img.shields.io/badge/content-CC_BY_4.0-6D28D9)](LICENSE)
[![Code license](https://img.shields.io/badge/code-MIT-15803D)](LICENSE-CODE)

[Start here](#start-here) · [Problem index](#numerical-problem-index) · [Study plans](#study-plans) · [NumPy labs](#numpy-labs) · [Contribute](CONTRIBUTING.md)

![Animated worked example. Scaled attention scores of 0.70711 and 0 become softmax weights of 0.66976 and 0.33024. Applying the weights to values 2 and 4 gives 2.66048.](docs/assets/attention-worked-example.gif)

## Start here

| If you want to… | Start with |
| --- | --- |
| Build your foundations | [Notation and foundations](AI_Engineering_Mathematics_Master_Handbook.md#1-foundation-map), then [Problem 001 on vector norms](AI_Engineering_200_Solved_Numerical_Problems.md#p001) |
| Practice calculations | [200-problem workbook](AI_Engineering_200_Solved_Numerical_Problems.md) or its [formula-to-problem index](AI_Engineering_200_Solved_Numerical_Problems.md#formula-to-problem-index) |
| Prepare for interviews | [200 core questions](AI_Engineering_Mathematics_Master_Handbook.md#2-the-200-core-interview-facts--questions-and-answers), [50 advanced questions](AI_Engineering_Mathematics_Master_Handbook.md#3-fifty-additional-senior-level-interview-gaps--questions-201250), and [15 design scenarios](AI_Engineering_Mathematics_Master_Handbook.md#7-senior-level-ai-engineering-scenarios--model-answers) |
| Derive a result | [15 whiteboard derivations](AI_Engineering_Mathematics_Master_Handbook.md#5-whiteboard-derivations-and-end-to-end-mathematical-understanding), including OLS, PCA, backpropagation, softmax, and RoPE |
| Reason about inference | [KV-cache sizing](AI_Engineering_200_Solved_Numerical_Problems.md#p191), [roofline analysis](AI_Engineering_200_Solved_Numerical_Problems.md#p192), and [quantization](AI_Engineering_200_Solved_Numerical_Problems.md#p187) |

The [handbook](AI_Engineering_Mathematics_Master_Handbook.md) includes 40 worked problems alongside its formulas, derivations, and labs. The [workbook](AI_Engineering_200_Solved_Numerical_Problems.md) adds 200 practice problems with intermediate calculations, final answers, and common pitfalls. Both can be read directly on GitHub.

## Numerical problem index

| Workbook problems | Focus |
| --- | --- |
| [001–040](AI_Engineering_200_Solved_Numerical_Problems.md#p001) | Vectors, matrices, linear systems, and decompositions |
| [041–071](AI_Engineering_200_Solved_Numerical_Problems.md#p041) | Derivatives, Taylor expansions, Jacobians, and Hessians |
| [072–100](AI_Engineering_200_Solved_Numerical_Problems.md#p072) | Optimization, regression, and numerical conditioning |
| [101–136](AI_Engineering_200_Solved_Numerical_Problems.md#p101) | Probability, statistics, and model evaluation |
| [137–150](AI_Engineering_200_Solved_Numerical_Problems.md#p137) | PCA, SVD, and dimension reduction |
| [151–180](AI_Engineering_200_Solved_Numerical_Problems.md#p151) | Neural networks, Transformers, and information theory |
| [181–200](AI_Engineering_200_Solved_Numerical_Problems.md#p181) | Post-training, precision, and inference systems |

For each problem, write down the shapes, units, and assumptions before reading the solution. [Browse all 201 formula entries](AI_Engineering_Mathematics_Master_Handbook.md#4-separate-formula-only-bank--201-must-remember-entries) · [Find a worked problem by formula number](AI_Engineering_200_Solved_Numerical_Problems.md#formula-to-problem-index)

## Example: attention by hand

Use query $q=(1,0)$, keys $k_1=(1,0)$ and $k_2=(0,1)$, and scalar values $v_1=2$ and $v_2=4$. The dot products are $(1,0)$. Dividing them by $\sqrt{2}$ and applying softmax gives weights of approximately $(0.66976,0.33024)$. The weighted sum is **2.66048**.

```python
from math import exp, isclose, sqrt

scores = (1 / sqrt(2), 0.0)
unnormalized = [exp(score - max(scores)) for score in scores]
weights = [weight / sum(unnormalized) for weight in unnormalized]
output = sum(weight * value for weight, value in zip(weights, (2, 4)))
assert isclose(output, 2.6604769, abs_tol=1e-6)
print(f"{output:.5f}")
```

Try masking one key or splitting the scores into blocks. [Causal attention exercise](AI_Engineering_200_Solved_Numerical_Problems.md#p170) · [Online softmax exercise](AI_Engineering_200_Solved_Numerical_Problems.md#p189)

## Study plans

| Time | How to use it |
| --- | --- |
| 2 hours | Review linear algebra, calculus and optimization, then probability, PCA, and formula recall. |
| 15 days | Work through the seven problem sets in order. Revisit incorrect solutions with new inputs. |
| 30 days | Start with foundations, implement the NumPy labs, then work through attention, memory, quantization, and interview scenarios. |

```mermaid
flowchart LR
    A["Linear algebra, calculus, and probability"] --> B["Optimization, regression, and PCA"]
    B --> C["Neural networks and attention"]
    C --> D["Precision, KV caches, and inference"]
```

[30-day practice schedule](AI_Engineering_Mathematics_Master_Handbook.md#suggested-30-day-practice-schedule) · [Interview readiness checklist](AI_Engineering_Mathematics_Master_Handbook.md#9-revision-checklist--progressively-test-yourself)

## NumPy labs

The handbook runs eight checks covering projections, PCA, finite-difference gradients, stable softmax, blockwise attention, quantization, gradient descent, and streaming variance. Copy the [lab suite](AI_Engineering_Mathematics_Master_Handbook.md#reference-lab-suite-eight-independent-assertions) into `labs.py`, then run it in a Python environment with NumPy.

```bash
python -m pip install numpy
python labs.py
```

The exercises use small synthetic inputs. Hardware sizing and latency calculations are analytical estimates.

## Contributing

Corrections, new worked problems, and reproducible numerical checks are welcome. Include the problem or formula number, assumptions, and expected result. [Contribution guide](CONTRIBUTING.md) · [Issues](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery/issues) · [Discussions](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery/discussions)

If the workbook helps you, [star it](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery), [fork it](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery/fork), or [follow Harshal Dharpure](https://github.com/harshalDharpure) for future projects. For a broader AI engineering interview bank and production study plan, see [Mathematics for AI Engineering](https://github.com/harshalDharpure/mathematics-for-ai-engineering).

Original educational material is licensed under [CC BY 4.0](LICENSE), and original code examples under [MIT](LICENSE-CODE). [Attribution details](LICENSING.md) · [The Inference AI](https://theinferenceai.tech)
