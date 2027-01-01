# AI Engineering Mathematics Mastery

> **Keep 99.99% of the variance. Can you still lose the entire signal?**

Start with a problem from the workbook. Try it before opening the solution.

![PCA exercise. Two equally common classes occupy the upper and lower halves of a feature plot and overlap along the horizontal coordinate. The horizontal feature has variance 400. The vertical feature has variance 0.04. The axes use different scales.](docs/assets/pca-workbook-problem.png)

## Try it on paper

Two independent features, $x_1$ and $x_2$, have variances **400** and **0.04**. The classes are balanced, and the sign of $x_2$ determines the class. Apply PCA to the centered features **without standardizing them**, then keep one component.

1. Which feature direction does PCA keep?
2. How much variance does that component explain?
3. What is the best population classification accuracy using the retained component alone?

<details>
<summary>Show a hint</summary>

The covariance matrix is diagonal. Compare its two eigenvalues, then ask which feature carries information about the label.

</details>

<details>
<summary>Check the worked solution</summary>

PCA keeps $x_1$, the direction associated with the larger eigenvalue. The retained fraction of variance is $400/(400+0.04)$, or approximately **99.99%**.

The class depends on $x_2$, which is independent of $x_1$. With balanced classes, even the best classifier using the retained component scores **50%** at the population level.

If you use PCA before a supervised model, measure downstream task quality as you vary the number of retained components. Explained variance measures reconstruction, and this example shows how it can miss a feature that predicts the label.

[Read the original workbook problem](AI_Engineering_200_Solved_Numerical_Problems.md#p145) · [Derive the PCA objective](AI_Engineering_Mathematics_Master_Handbook.md#d03--spectral-theorem-intuition-and-pca-objective)

</details>

## Pick up the books

**[Worked-problem workbook](AI_Engineering_200_Solved_Numerical_Problems.md)**

Start here when you want to calculate. It contains 200 exercises with substitutions, intermediate steps, final answers, and common mistakes. Use the [formula-to-problem index](AI_Engineering_200_Solved_Numerical_Problems.md#formula-to-problem-index) to find an exercise for any of the 201 numbered formula entries.

**[Mathematics master handbook](AI_Engineering_Mathematics_Master_Handbook.md)**

Use this when you want the derivation or the assumptions behind a formula. It adds 40 worked problems, 15 derivations, 250 interview questions with answers, and eight NumPy labs. Start with the [foundation map](AI_Engineering_Mathematics_Master_Handbook.md#1-foundation-map) or open the [formula bank](AI_Engineering_Mathematics_Master_Handbook.md#4-separate-formula-only-bank--201-must-remember-entries).

## Numerical problem index

| If you want to practice | Open the workbook |
| --- | --- |
| Vectors, matrices, linear systems, and decompositions | [001–040](AI_Engineering_200_Solved_Numerical_Problems.md#p001) |
| Derivatives, Taylor expansions, Jacobians, and Hessians | [041–071](AI_Engineering_200_Solved_Numerical_Problems.md#p041) |
| Optimization, regression, and conditioning | [072–100](AI_Engineering_200_Solved_Numerical_Problems.md#p072) |
| Probability, statistics, and model evaluation | [101–136](AI_Engineering_200_Solved_Numerical_Problems.md#p101) |
| PCA, SVD, and dimension reduction | [137–150](AI_Engineering_200_Solved_Numerical_Problems.md#p137) |
| Neural networks, attention, and information theory | [151–180](AI_Engineering_200_Solved_Numerical_Problems.md#p151) |
| Post-training, precision, and inference capacity | [181–200](AI_Engineering_200_Solved_Numerical_Problems.md#p181) |

## Study plans

- **One sitting.** Pick a derivation and solve a related problem without looking at the answer. Start with [least squares](AI_Engineering_Mathematics_Master_Handbook.md#d02--projection-onto-an-arbitrary-subspace-and-ols) and [fitting a regression line](AI_Engineering_200_Solved_Numerical_Problems.md#p090).
- **15 days.** Work through the seven workbook sections in order. Rerun missed problems with different inputs and write down the assumption or algebra step you missed.
- **30 days.** Use the [handbook schedule](AI_Engineering_Mathematics_Master_Handbook.md#suggested-30-day-practice-schedule) to alternate between proofs, code, and [engineering scenarios](AI_Engineering_Mathematics_Master_Handbook.md#7-senior-level-ai-engineering-scenarios--model-answers).

## NumPy labs

Copy the [handbook lab block](AI_Engineering_Mathematics_Master_Handbook.md#reference-lab-suite-eight-independent-assertions) into `labs.py`. It checks eight calculations, including finite-difference gradients, online attention, quantization, and streaming variance. The labs use synthetic inputs and run on a CPU.

```bash
python -m pip install numpy
python labs.py
```

## Contributing

Found a wrong answer or a clearer derivation? Include the exercise ID, assumptions, and a small check if you can. [Contribution guide](CONTRIBUTING.md) · [Report a correction](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery/issues/new/choose) · [Discuss a solution](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery/discussions)

Keep a copy for your study notes by [forking the workbook](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery/fork), or [star it](https://github.com/harshalDharpure/AI-Engineering-Mathematics-Mastery) to find it again. [Follow Harshal Dharpure](https://github.com/harshalDharpure) · [Companion question bank](https://github.com/harshalDharpure/mathematics-for-ai-engineering)

Original educational material is licensed under [CC BY 4.0](LICENSE), and original code examples under [MIT](LICENSE-CODE). [Attribution details](LICENSING.md) · [The Inference AI](https://theinferenceai.tech)
