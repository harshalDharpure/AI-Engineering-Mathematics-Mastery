# AI Engineering Mathematics Master Handbook
## From first principles to senior-level interview reasoning

**Study edition · The Inference AI**

A standalone reference for ML, deep learning, LLM training, post-training, retrieval, numerical computing, and CPU/NPU inference engineering.

> This handbook consolidates the two-hour masterclass, the 200 interview traps and the formula collection into an answer-first reference. It adds the mathematical prerequisites, derivations, worked calculations and systems reasoning that are commonly missing from introductory courses. It is not a guarantee of compensation or a substitute for five years of production experience; it is designed to accelerate the acquisition of the mathematical reasoning expected in experienced engineers.

## How to use this handbook

- **First 2 hours:** 40 min linear algebra, 40 min calculus and optimization, 30 min statistics and PCA, 10 min closed-book recall.
- **Next 7 days:** Reproduce the key derivations and solve the worked problems without looking at their answers.
- **Next 30 days:** Implement the concepts, run controlled experiments, debug failure cases and explain trade-offs.
- **Interview answer structure:** definition → equation → assumptions → example → failure mode → production implication.
- **Notation:** vectors are column vectors unless a data matrix explicitly stores observations as rows. Gradients are columns. Transposes are denoted by $^T$. Logs are natural unless indicated. $n$ is sample count, $d$ feature dimension, $k$ retained rank, $\theta$ model parameters. All expressions are real-valued unless otherwise stated. A star denotes an optimum or a reference value. Equations use LaTeX Markdown math; use a math-enabled Markdown reader for rendering. For complex matrices replace transposes with conjugate transposes where appropriate.

## Contents

1. [Foundation map and notation](#1-foundation-map)
2. [200 core interview questions and answers](#2-the-200-core-interview-facts--questions-and-answers)
3. [Advanced questions 201-250](#3-fifty-additional-senior-level-interview-gaps--questions-201250)
4. [Formula bank](#4-separate-formula-only-bank--201-must-remember-entries)
5. [Whiteboard derivations](#5-whiteboard-derivations-and-end-to-end-mathematical-understanding)
6. [Fully worked numerical practice](#6-fully-worked-problems-basic-to-production-level)
7. [Senior AI engineering scenarios and model answers](#7-senior-level-ai-engineering-scenarios--model-answers)
8. [Implementation labs and verification](#8-implementation-laboratories-and-verification)
9. [Revision and interview readiness checklist](#9-revision-checklist--progressively-test-yourself)

---

# 1. Foundation map

| Mathematical area | What it answers | Where AI engineers use it |
|---|---|---|
| Linear algebra | How do representations and transformations work? | Embeddings, matrix multiplications, attention, low-rank adapters, kernels |
| Calculus | How does an output change as inputs/parameters change? | Backpropagation, sensitivity, optimization, normalization |
| Optimization | How do we minimize or maximize a goal? | Training, fine-tuning, constrained serving decisions |
| Probability | How do we describe uncertain outcomes? | Token distributions, sampling, probabilistic models |
| Statistics | What can we infer from observed data? | Evaluation, confidence intervals, experiments, monitoring |
| Information theory | How do distributions differ and how uncertain are they? | Cross-entropy, distillation, preference training |
| Numerical analysis | How do mathematical operations behave on finite-precision hardware? | Quantization, stable kernels, accumulation, conditioning |
| PCA and spectral analysis | Which directions capture the most variance or structure? | Compression, exploration, dimensionality reduction |

A dataset of three houses with area, bedroom count and age is a matrix with three observations and three features. A single observation is a vector. A linear predictor maps the feature vector to a scalar using $w^Tx+b$. The loss measures prediction error, calculus calculates how to improve parameters, an optimizer performs updates, and statistics quantifies generalization.

A scalar is a single value; a vector has one axis; a matrix has two axes; an array called a tensor may have arbitrary axes. Array **order** (number of axes), matrix rank (independent directions), and tensor decomposition rank are different. Always write shapes beside equations.


## Mathematical notation and first-principles mini-reference

| Symbol | Read it as | Example |
|---|---|---|
| $\sum_{i=1}^n a_i$ | Add all terms | $2+3+4=9$ |
| $\prod_{i=1}^n a_i$ | Multiply all terms | $2\times3\times4=24$ |
| $x\in\mathbb R^d$ | A d-dimensional real vector | $(3,4)\in\mathbb R^2$ |
| $\arg\min_x f(x)$ | Input that minimizes f | For $(x-3)^2$, x=3 |
| $\min_x f(x)$ | Minimum output | For $(x-3)^2$, value=0 |
| $\forall,\exists$ | For every, there exists | Independence tests require statements about every coefficient vector |
| $\partial,\nabla$ | Partial derivative, gradient | $\nabla(x^2+y^2)=(2x,2y)^T$ |
| $E[X], P(A)$ | Expectation, event probability | Bernoulli expectation equals success probability |
| $\odot,\otimes$ | Hadamard, Kronecker product | Not ordinary multiplication |
| $\approx,\propto$ | Approximately equal, proportional | $p_i\propto e^{z_i}$ |

Basic arithmetic and operations:

- Vector addition is coordinatewise: $(2,3)+(4,5)=(6,8)$. Scalar multiplication: $3(2,3)=(6,9)$.
- Matrix addition requires equal shapes and acts entrywise. Scalar multiplication and Hadamard multiplication also act entrywise; ordinary matrix multiplication contracts one dimension.
- A row vector is conventionally $1\times d$ and a column vector $d\times1$. For two columns, $a^Tb$ is scalar, whereas $ab^T$ is a matrix (outer product).
- Identity matrix has ones on the diagonal and zeros elsewhere. A diagonal matrix has zero off-diagonal entries. A square symmetric matrix equals its transpose. A triangular matrix has zeros above or below its diagonal.
- For positive a,b: $\ln(ab)=\ln a+\ln b$, $\ln(a/b)=\ln a-\ln b$, $\ln(a^c)=c\ln a$, $e^{\ln a}=a$. Exponentials multiply when exponents add: $e^{a+b}=e^ae^b$.
- Factorial $n!=n(n-1)\cdots1$, with $0!=1$; combinations $\binom nk=n!/[k!(n-k)!]$. Probability models often use combinations to count outcomes.
- Geometric sum: $\sum_{j=0}^{n-1}r^j=(1-r^n)/(1-r)$ when $r\ne1$. Infinite sum is $1/(1-r)$ if $|r|<1$. This explains normalization of geometric weights and Adam bias correction.
- Arithmetic sum: $\sum_{i=1}^n i=n(n+1)/2$; squared sum $\sum_{i=1}^n i^2=n(n+1)(2n+1)/6$.
- Percent change is $(new-old)/old$ times 100% when old is nonzero. A change from 90% to 92% is 2 percentage points, not a 2% relative increase.

### Conceptual diagrams

**One-dimensional orthogonal projection (schematic)**

```text
y
^         a=(3,4)
|        /|
|       / |  residual (0,4)
|      /  |
|     /   |
+--------->------------> x
0       projection=(3,0)     span of b=(1,0)
```

**How the mathematics fits together in training**

```text
Dataset X --> model parameters W --> predictions / logits
                    ^                         |
                    |                         v
             optimizer update <-- gradients <-- loss
              optimization        calculus     probability
```

**PCA workflow with shapes**

```text
X (n×d)
  | center using training mean
Xc (n×d) -- thin SVD --> U, S, V
                          | top k columns of V
                          v
                        W (d×k)
                          |
                 Z = Xc W (n×k)
                          |
                 Xhat = Z W^T + mean (n×d)
```

**Attention workflow per head**

```text
Q (tq×dk) -- multiply by K^T --> scores (tq×tk)
                                  |
                        scale + mask + softmax
                                  v
                              weights
                                  |
                          multiply by V (tk×dv)
                                  v
                             output (tq×dv)
```

The matrix shapes reveal exactly which dimension is contracted; they also determine compute and memory estimates.

---

# 2. The 200 core interview facts — questions and answers

## Linear algebra: 1–40

**1. What is a vector beyond a list of numbers?**  
A vector is an element of a vector space; coordinates depend on the basis. It can encode direction, features, token representations or model parameters. For example, a 768-dimensional embedding is not necessarily interpretable feature by feature. Its geometry matters.

**2. Is dimension the same as magnitude?**  
No. The vector $(3,4)$ has dimension two and Euclidean magnitude five. A vector in a million-dimensional space can still have a tiny norm. Shape errors and scaling errors are distinct debugging problems.

**3. Why is the zero vector important?**  
It is the additive identity and belongs to every vector subspace. It is mapped to zero by every linear map. If a proposed transformation sends zero to a nonzero vector, it is not linear.

**4. How do you construct a unit vector?**  
Divide a nonzero vector by its Euclidean norm. This preserves its direction and produces length one. A zero vector cannot be normalized; production code needs an explicit zero-norm policy.

**5. What distinguishes L1 and L2 norms?**  
L1 sums absolute values; L2 is the square root of the sum of squares. L1 penalties can yield sparse optimal coefficients because of the kink at zero; squared L2 penalties smoothly shrink weights. Sparsity does not automatically translate into speed without supporting kernels.

**6. Why use squared L2 instead of L2 in losses?**  
Squared L2 has gradient $2x$ and avoids a square root. The ordinary norm has gradient $x/\|x\|_2$ away from zero and is nondifferentiable at zero. Squared L2 is not itself a norm because it violates absolute homogeneity.

**7. What information is encoded in a dot product?**  
Magnitude and directional alignment: $a^Tb=\|a\|\|b\|\cos\phi$. A large dot product can arise simply from large norms. Attention uses dot products, not necessarily normalized cosine similarity.

**8. Is cosine similarity invariant to scaling?**  
Yes, under positive scalar rescaling of either nonzero vector. Negative rescaling flips the sign. If both vectors are unit length, cosine similarity equals their dot product.

**9. Is cosine distance always a mathematical metric?**  
No. The commonly used $1-\cos\phi$ can violate the triangle inequality. Angular distance and Euclidean distance on unit-normalized vectors have different metric properties. Choose an indexing distance compatible with the retrieval objective.

**10. Does zero dot product imply statistical independence?**  
No. It implies orthogonality in the chosen inner product. Statistical independence is a property of a joint probability distribution; even zero covariance does not generally imply independence.

**11. Can orthogonal vectors both have nonzero length?**  
Yes: $(1,0)$ and $(0,1)$ are nonzero and perpendicular. Zero is orthogonal to every vector but is not a direction and cannot serve as an eigenvector.

**12. Orthogonal versus orthonormal?**  
Orthogonal vectors have pairwise zero inner products. Orthonormal vectors also have unit length. A matrix of orthonormal columns satisfies $Q^TQ=I$, simplifying projections.

**13. How is an angle recovered from two vectors?**  
Use $\arccos(a^Tb/(\|a\|\|b\|))$. For floating-point computations, clamp the normalized dot product to [-1,1] before arccos to avoid rounding-domain errors; neither vector may have zero norm.

**14. Why does feature scaling matter for Euclidean distance?**  
Distances square coordinate differences, so features with larger numerical units can dominate. Standardization may help when comparable feature influence is desired; it is not automatically appropriate for every physical or learned representation.

**15. Normalization versus standardization?**  
Unit normalization changes vector length; min–max normalization rescales a feature interval; z-score standardization centers and scales a feature. They are different operations with different geometric effects. Fit dataset-dependent statistics only on training data.

**16. What is a vector space?**  
A set with vector addition and scalar multiplication satisfying the vector-space axioms, including closure, identities and inverses. The positive quadrant alone is not a real vector space because negative scalar multiplication leaves it.

**17. What is linear independence?**  
Vectors $v_i$ are independent if $\sum_i c_iv_i=0$ implies all coefficients are zero. For example, $(1,2)$ and $(2,4)$ are dependent. Redundant columns can make parameter estimation non-identifiable.

**18. What makes a set a basis?**  
It must both span the space and be linearly independent. Every element then has a unique coordinate representation. A spanning set with redundant vectors is not a basis.

**19. What is dimension?**  
The number of elements in any basis of a finite-dimensional vector space. A plane embedded in 3D may have intrinsic linear dimension two even though its points have three coordinates.

**20. Is a basis unique?**  
No. Standard coordinate axes, rotated orthonormal axes, and many nonorthogonal bases can span the same space. PCA selects a basis using covariance structure.

**21. What is the span of vectors?**  
All their linear combinations. The span of one nonzero vector is a line through the origin; two independent vectors in $\mathbb R^3$ span a plane through the origin.

**22. Can three vectors in two dimensions be independent?**  
No. Independence count cannot exceed ambient dimension. This fact generalizes to matrices whose rank is bounded by their smaller dimension.

**23. What is matrix rank?**  
The dimension of its column space, equal to the dimension of its row space. In exact arithmetic it is the count of nonzero singular values; in numerical computing use a tolerance appropriate to scale and precision.

**24. Column space versus null space?**  
Column space is the set of possible outputs $Ax$. Null space is the set of inputs satisfying $Ax=0$. If the null space is nontrivial, multiple inputs can produce the same output.

**25. State rank-nullity and explain it.**  
For an $m\times n$ matrix, rank plus nullity equals $n$. It partitions input degrees of freedom into retained independent output directions and directions erased by the transformation.

**26. What changes under a change of basis?**  
Coordinates change, the underlying object does not. If $B$ holds basis vectors as columns, then $x=B[x]_B$. For a square basis, $[x]_B=B^{-1}x$. A linear operator's representation becomes $B^{-1}AB$.

**27. Linear versus affine map?**  
A linear map satisfies additivity and homogeneity. $Ax+b$ is affine and is linear only when $b=0$. Deep learning libraries often call affine layers linear layers as a convention.

**28. Why are matrices representations of linear maps?**  
Knowing the transformed basis vectors tells us the transformation of every vector by linearity. Those transformed basis vectors become the columns of the matrix.

**29. Is matrix multiplication commutative?**  
Generally no. A rotation followed by a nonuniform scale can differ from a scale followed by rotation. The order of Transformer projections and reshapes cannot be interchanged casually.

**30. What property permits choosing a multiplication order?**  
Associativity: $(AB)C=A(BC)$. With compatible shapes, changing parenthesization changes intermediate memory and compute cost but not the exact mathematical result. Floating-point results can differ slightly.

**31. How do you check multiplication dimensions?**  
An $(m\times n)$ matrix times an $(n\times p)$ matrix produces $(m\times p)$. A single element is a row-column dot product. Track batch dimensions separately.

**32. What happens when transposing a product?**  
$(AB)^T=B^TA^T$. This reversal is essential in chain-rule gradients and in deriving the transpose of a composite linear map.

**33. When is a square matrix invertible?**  
Equivalent conditions are nonzero determinant, full rank, trivial null space, and all singular values nonzero. A unique solution exists for every right-hand side.

**34. What does singular mean?**  
No ordinary inverse exists. A singular square matrix collapses some nonzero direction to zero. This matters for identical or linearly dependent features.

**35. How do determinants behave under multiplication?**  
$\det(AB)=\det(A)\det(B)$ for square compatible matrices. Geometrically, volume changes multiply.

**36. How does determinant behave under transpose?**  
It is unchanged: $\det(A^T)=\det(A)$. Transposing also leaves singular values unchanged.

**37. What is the determinant of the inverse?**  
For invertible A, $\det(A^{-1})=1/\det(A)$. A very small determinant alone is not a reliable conditioning diagnosis because determinant depends on dimension and overall scaling.

**38. Is inverse a reciprocal of each element?**  
No. Matrix inversion gives $AA^{-1}=I$. Elementwise division is an entirely different operation. Likewise, matrix powers are not generally elementwise powers.

**39. What can Gaussian elimination reveal?**  
Row operations produce echelon form to find pivots; a contradictory row yields no solution, a consistent system with free variables yields infinitely many, and a consistent system with a pivot in every variable column yields a unique solution. Gauss–Jordan also eliminates above pivots. Pivoting reduces numerical issues.

**40. Why solve linear systems rather than form inverses?**  
A solve avoids explicitly storing and multiplying by the inverse and often improves accuracy and performance. Use LU, Cholesky, QR or SVD according to structure. In regression, avoid naively inverting $X^TX$.

## Advanced linear algebra: 41–65

**41. What is the domain of the standard eigenvalue equation?**  
A square linear operator maps a vector back into the same space, allowing $Av=\lambda v$. Rectangular matrices instead admit singular-value decompositions.

**42. Why is the zero vector excluded as an eigenvector?**  
Because it trivially satisfies the equation for every scalar and provides no eigen-direction. A nonzero eigenvector can correspond to eigenvalue zero.

**43. What kinds of eigenvalues are possible?**  
Positive, negative, zero and complex. A real rotation may have complex eigenvalues. Eigenvalues of a real symmetric matrix are real.

**44. Why are symmetric matrices special?**  
The spectral theorem guarantees a real orthonormal eigenbasis for real symmetric matrices. Covariance and Hessian matrices (under smoothness assumptions) have this structure.

**45. When are eigenvectors orthogonal?**  
Eigenvectors belonging to distinct eigenvalues of a real symmetric operator are orthogonal. General nonsymmetric matrices need not have orthogonal eigenvectors.

**46. Does a repeated eigenvalue guarantee multiple independent eigenvectors?**  
No. Algebraic multiplicity counts root repetitions; geometric multiplicity measures the eigenspace dimension. A defective matrix has insufficient independent eigenvectors.

**47. When is a matrix diagonalizable?**  
When it has a complete eigenbasis over the field considered. The matrix with rows (1,1) and (0,1) is defective despite having eigenvalue one twice.

**48. What is orthogonal diagonalization?**  
$A=Q\Lambda Q^T$ for a real symmetric A. The columns of Q are orthonormal eigenvectors; this makes inverse equal to transpose. Symmetric positive semidefinite matrices have nonnegative eigenvalues.

**49. What are the eigenvalues of diagonal or triangular matrices?**  
Their diagonal entries, including multiplicity. This is useful for checking algebra and interpreting diagonal preconditioners.

**50. How is trace related to eigenvalues?**  
Trace is the sum of diagonal entries, equal to the sum of eigenvalues counted with algebraic multiplicity. For a covariance matrix, trace is total feature variance.

**51. How is determinant related to eigenvalues?**  
It equals their product, including multiplicity. A zero eigenvalue makes a square matrix singular.

**52. What do signed eigenvalues mean geometrically?**  
An eigenvalue's absolute value gives scaling along its direction; a negative real value reverses direction; zero collapses it. The spectral radius is the largest eigenvalue magnitude, not necessarily the operator norm.

**53. What do orthogonal matrices preserve?**  
Euclidean norms, distances, dot products and angles. They may still change individual coordinates. Rotations used in RoPE preserve norm in exact arithmetic.

**54. What are possible determinants of a real orthogonal matrix?**  
+1 or -1. In dimension two these represent orientation-preserving rotations or orientation-reversing reflections. More generally they preserve lengths and have determinant magnitude one.

**55. Does Gram–Schmidt produce a unique set of axes?**  
No. Input order changes the resulting orthonormal basis. Its subspace is unchanged if the input vectors are independent and arithmetic is exact.

**56. Why can Gram–Schmidt fail numerically?**  
Subtraction between nearly parallel vectors can lose precision, leading to loss of orthogonality. Modified Gram–Schmidt and Householder QR are more robust techniques. Check $\|Q^TQ-I\|$.

**57. What is a condition number?**  
A measure of sensitivity of a problem to perturbations. In the 2-norm for nonsingular square A it is $\sigma_{max}/\sigma_{min}$. More significant digits can be lost when the condition number is large.

**58. Can an invertible matrix be difficult to solve?**  
Yes. A mathematically nonsingular matrix with tiny minimum singular value amplifies perturbations. FP32 or lower precision may fail to resolve weak directions. Inspect singular values and residuals; consider regularization.

**59. What is SVD and when does it exist?**  
Every real matrix has $A=U S V^T$ with orthonormal singular vectors and nonnegative singular values. It generalizes spectral factorization to rectangular matrices and reveals rank and conditioning.

**60. Are singular values signed?**  
No. They are square roots of eigenvalues of $A^TA$; for a rectangular matrix there may be extra zero eigenvalues outside the usual min(m,n) list. For a real symmetric matrix, singular values are absolute eigenvalues.

**61. How does SVD reveal rank?**  
Exact rank is the number of positive singular values. Numerical rank depends on tolerance. The user must not assume a tiny computed positive singular value represents meaningful information.

**62. Why is truncated SVD optimal?**  
The Eckart–Young–Mirsky theorem says retaining the largest k singular components minimizes rank-k approximation error in Frobenius and spectral norms. This does not guarantee performance on a downstream task.

**63. What is Einstein summation?**  
Repeated summation indices are implicitly summed, e.g. $C_{ij}=A_{ik}B_{kj}$. In einsum notation the explicit expression is 'ik,kj->ij'. Indices identify contraction axes, not merely shapes.

**64. Does tensor rank mean number of dimensions?**  
In many programming APIs, rank colloquially means array order, but mathematical tensor rank refers to a decomposition notion and is not unique across definitions. Prefer the terms order, shape, CP rank or Tucker ranks explicitly.

**65. What determines dense matrix multiplication cost?**  
Classical multiplication has roughly $2mnp$ floating-point operations when a multiply-add counts as two. Runtime also depends on memory layout, transfer, precision, hardware throughput and reuse. FLOP count alone is insufficient.

## Calculus: 66–95

**66. What does a derivative measure?**  
Instantaneous rate of change, defined by the limit of the difference quotient. A finite difference approximates this limit; in floating point extremely small steps can suffer cancellation.

**67. Does continuity imply differentiability?**  
No. Absolute value is continuous at zero but has different left and right slopes. Differentiability does imply continuity at the point.

**68. What is the derivative of a constant?**  
Zero. But a quantity treated as constant must actually be independent of the differentiated variable. Detaching a tensor deliberately changes which dependence the autodiff graph sees.

**69. What is the power rule?**  
The derivative of $x^n$ is $nx^{n-1}$ wherever the function and derivative are defined. For arbitrary real exponents, domain restrictions matter.

**70. What is special about the exponential?**  
The derivative of $e^x$ is $e^x$. For base $a>0$, derivative of $a^x$ is $a^x\ln a$. Exponentials can overflow in low precision.

**71. What is the logarithmic derivative?**  
$d\ln x/dx=1/x$ for real positive x. Log probabilities make products of probabilities into sums and improve numerical handling of small probabilities.

**72. Why is the product rule not multiplication of derivatives?**  
Both factors change, so first-order changes add: $(uv)'=u'v+uv'$. For x squared, applying product rule to x times x gives $2x$, not one.

**73. State the quotient rule.**  
$(u/v)'=(u'v-uv')/v^2$, assuming the denominator is nonzero. Near-zero denominators can produce unstable values and gradients.

**74. Why is chain rule central to deep learning?**  
A loss is composed of layers, activations and projections. Gradients propagate through the composition, multiplying local derivatives and summing contributions from branching dependencies.

**75. Are derivatives global descriptions?**  
No, they are local. A negative gradient predicts an infinitesimal decrease, not necessarily a decrease after an arbitrarily large step.

**76. Does zero derivative guarantee a minimum?**  
No. $x^3$ has a stationary point at zero without a minimum; $-x^2$ has a stationary maximum. Consider curvature and nearby values.

**77. Local versus global optimum?**  
A local optimum is best in some neighborhood; a global optimum is best over the feasible set. Deep-network objectives are generally nonconvex; lower training loss does not necessarily imply better generalization.

**78. What is a partial derivative?**  
Change with respect to one coordinate while holding the others fixed. For $f(x,y)=x^2+3xy+y^2$, partial x is $2x+3y$ and partial y is $3x+2y$.

**79. What is the gradient?**  
For a scalar function of n variables, a column of its n first-order partial derivatives. A loss over 1 billion parameters has a gradient of corresponding dimension, although implementation stores distributed parameter-shaped tensors.

**80. Which way does the gradient point?**  
The steepest local ascent direction under the Euclidean norm is the normalized gradient, when it is nonzero. Other norm constraints yield different steepest directions; preconditioning changes geometry.

**81. What is a directional derivative?**  
For unit direction u, it is $\nabla f^Tu$. The gradient norm is the largest directional derivative over unit Euclidean directions, by Cauchy–Schwarz.

**82. Why is gradient perpendicular to level curves?**  
For a differentiable path staying on a level set, the total derivative of f along that path is zero. Hence the gradient is orthogonal to its tangent at regular points.

**83. What is a Jacobian?**  
For vector-valued f, the matrix of first derivatives. It describes the local linear map from small input perturbations to output perturbations: $\Delta y\approx J\Delta x$.

**84. What shape is the Jacobian?**  
For f from n inputs to m outputs, shape is m by n under output-row convention. Reverse-mode autodiff commonly evaluates vector–Jacobian products without forming the full matrix.

**85. What is a Hessian?**  
The matrix of second partial derivatives of a scalar function. It captures local curvature and enables Newton-type reasoning. It is usually prohibitively large to store for LLMs.

**86. When is the Hessian symmetric?**  
Continuous second partial derivatives in a neighborhood suffice for equality of mixed partials. Nonsmooth activations and noisy finite differences can complicate this assumption.

**87. What does positive-definite Hessian mean at a stationary point?**  
Under the usual twice-differentiable local conditions, it guarantees a strict local minimum. A negative-definite Hessian guarantees a strict local maximum.

**88. What does an indefinite Hessian indicate at a stationary point?**  
There exist directions of positive and negative curvature, producing a saddle point, assuming smoothness. For $x^2-y^2$, the origin is the simplest example.

**89. Is a semidefinite Hessian enough?**  
No. Both $x^4$ and $-x^4$ have zero Hessian at zero, but one has a strict minimum and the other a strict maximum. Higher-order behavior can matter.

**90. How do Jacobians compose?**  
If $y=g(x)$ and $z=f(y)$, then $J_{f\circ g}=J_fJ_g$. For scalar loss L, $\nabla_x L=J_g^T\nabla_yL$. This is why transpose/order conventions matter.

**91. What does a Taylor polynomial approximate?**  
Function behavior near an expansion point using derivatives. An infinite Taylor series equals the function only under appropriate convergence conditions, not merely because the function is infinitely differentiable.

**92. Taylor versus Maclaurin?**  
Maclaurin is the Taylor expansion centered at zero. Example: $e^x=1+x+x^2/2!+\cdots$ for all real x.

**93. Why does Taylor approximation deteriorate?**  
Truncation error depends on higher derivatives and distance from the expansion point. A local quadratic model can be unreliable far from the current parameters.

**94. What is linearization?**  
The first-order approximation $f(a+h)\approx f(a)+\nabla f(a)^Th$. It approximates nonlinear functions locally but does not remove their global nonlinearity.

**95. Autodiff versus finite differences?**  
Autodiff differentiates elementary operations using the chain rule, subject to floating-point accuracy. Finite difference approximates derivatives via perturbed function values and is sensitive to step size. Symbolic differentiation constructs derivative expressions.

## Optimization and regression: 96–120

**96. What defines an optimization problem?**  
An objective, variables, feasible set and optimization criterion. A training objective might combine token negative log-likelihood and regularization; a serving objective might trade latency and throughput under memory constraints.

**97. Is loss the same as metric?**  
No. Cross-entropy is differentiable with respect to logits, while accuracy has discrete decisions. Optimize a suitable loss, evaluate behavior with relevant task and system metrics.

**98. Why subtract the gradient?**  
First-order Taylor gives $L(\theta-\eta g)\approx L(\theta)-\eta\|g\|^2$ for small positive learning rate. This justifies descent locally.

**99. What does learning rate control?**  
It scales parameter updates, not epochs. Effective learning rate can vary across parameters via adaptive methods and through schedules.

**100. Why can a learning rate be too large?**  
A step can overshoot a minimum. In a scalar quadratic $L=aw^2/2$, stability of fixed-step gradient descent requires $0<\eta<2/a$ for positive a.

**101. Why can a learning rate be too small?**  
Updates become tiny, progress slows and rounding can erase them in low precision. More steps may also increase compute cost without useful improvement.

**102. What is batch gradient descent?**  
Each gradient uses all training examples. It is deterministic conditional on fixed data, operations and parameters, but computationally expensive for large datasets.

**103. What is stochastic gradient descent?**  
Strict SGD uses one sampled example per update. Under suitable sampling its gradient is unbiased for the empirical average. The noise can affect generalization and trajectories.

**104. Why use mini-batches?**  
They balance hardware utilization, memory consumption and gradient noise. The effective batch may include gradient accumulation across microbatches and data-parallel workers.

**105. How does momentum work?**  
It integrates past gradients, attenuating oscillations and accelerating persistent directions. State updates and learning-rate conventions must match; compare algorithms only under equivalent tuning.

**106. What does Adam track?**  
Exponentially weighted first and uncentered second moments of gradients, with bias correction. It scales each coordinate adaptively. The second moment is not the same as centered gradient variance.

**107. Adam versus AdamW?**  
AdamW applies decoupled weight decay directly to parameters instead of feeding the L2 penalty through Adam's adaptive gradient scaling. They are not generally equivalent for adaptive methods.

**108. What does gradient clipping do?**  
Global norm clipping rescales a gradient if its norm exceeds a threshold, retaining its direction. Elementwise clipping can change direction. Clipping prevents excessively large updates but does not eliminate all instability.

**109. Vanishing versus exploding gradients?**  
Repeated multiplication of Jacobians can attenuate or amplify signals. Monitor layerwise gradient norms. Residual connections, initialization and normalization are useful, but do not universally solve every failure.

**110. Why distinguish saddles from minima?**  
At a saddle, some perturbations reduce and others increase the loss. Small gradient alone does not demonstrate local optimality. Curvature diagnostics can explain plateaus.

**111. What is a convex function?**  
$f(tx+(1-t)y)\le tf(x)+(1-t)f(y)$ for t in [0,1]. Over a convex feasible set, a local minimum is global. A differentiable convex function has supporting tangent hyperplanes.

**112. What is strong convexity?**  
It adds a positive quadratic lower bound to the convexity inequality. For twice-differentiable functions on a convex domain, $H\succeq mI$ with m positive suffices. It gives a unique minimizer if one exists and stronger convergence guarantees.

**113. Why does L1 promote sparsity but L2 does not usually do so?**  
The L1 penalty has a kink at zero. A range of gradients can satisfy subgradient optimality at exactly zero. L2 has a smooth derivative proportional to the coefficient.

**114. Can regularization damage a model?**  
Yes. Too large a penalty creates underfitting. Choose strength using validation performance and target constraints, not training loss alone.

**115. Is polynomial regression linear regression?**  
It can be linear in the coefficients despite nonlinear input features, such as $w_0+w_1x+w_2x^2$. Nonlinear least squares instead involves nonlinear dependence on parameters.

**116. What is ordinary least squares?**  
It minimizes the sum of squared residuals. With a full-column-rank design matrix, the unique solution satisfies $X^TX\beta=X^Ty$. A QR or SVD solve is usually preferable to an explicit inverse.

**117. MSE versus MAE?**  
MSE penalizes large residuals quadratically and is sensitive to outliers. MAE penalizes linearly, is more robust, and is nonsmooth at zero. Under appropriate noise assumptions squared loss targets the conditional mean and absolute loss targets a conditional median.

**118. Can R-squared be negative?**  
Yes, especially on test data if residual sum of squares exceeds the baseline total sum of squares. With constant targets the usual formula is undefined unless a convention is chosen.

**119. Correlation versus regression?**  
Correlation is symmetric standardized association; regression is directional prediction of a response given predictors. Neither alone establishes causal effects.

**120. Why does multicollinearity matter?**  
Highly dependent predictors make coefficient estimates unstable and may inflate their standard errors. Ridge regression, feature selection or reparameterization may help. Predictive stability must be evaluated separately.

## Statistics and probability: 121–150

**121. When is the arithmetic mean misleading?**  
In skewed or heavy-tailed samples one extreme observation can dominate it. Compare median, quantiles and distribution shape to understand the data rather than summarizing with one number.

**122. Why is median robust?**  
Median depends mainly on ordering rather than magnitude of extreme observations. It minimizes sum of absolute deviations. In a dataset with an even number of observations, common definitions average the two central values.

**123. What is mode?**  
A most frequent value (discrete data) or a density maximum (continuous distribution). There may be multiple modes; estimated modes depend on binning or smoothing.

**124. Why is sample variance divided by n−1?**  
Estimating the sample mean imposes one linear constraint on centered deviations. For IID observations with finite variance, division by n−1 yields an unbiased variance estimate. The Gaussian MLE with estimated mean instead divides by n.

**125. Why does standard deviation use a square root?**  
Variance is measured in squared units, so the square root restores the original units. Standard deviation is not generally an unbiased estimator merely because sample variance is unbiased.

**126. Is standard deviation prediction accuracy?**  
No. It describes variability of a variable. For model errors, explicitly measure residual distribution or error metrics. Standard error of an estimator is distinct from raw data standard deviation.

**127. Why is covariance scale-dependent?**  
Rescaling X by a and Y by b multiplies covariance by ab. Covariance can be positive, negative or zero and preserves physical units of both variables multiplied.

**128. Why use Pearson correlation?**  
It divides covariance by standard deviations, making it dimensionless in [-1,1] for variables with positive finite variances. If a variable is constant, correlation is undefined.

**129. Does uncorrelated mean independent?**  
No. If X is symmetric about zero and Y=X², they can have zero covariance but are dependent. For jointly Gaussian variables, zero covariance implies independence.

**130. Does Pearson correlation detect every relationship?**  
No, it measures linear association. A strong U-shaped relationship can have nearly zero Pearson correlation. Rank correlation or nonlinear dependence measures may answer different questions.

**131. What is conditional probability?**  
$P(A|B)=P(A\cap B)/P(B)$ when $P(B)>0$. Conditioning changes the sample space available to the probability calculation.

**132. What does Bayes' theorem do?**  
It updates a prior using likelihood and normalizing evidence. Rare-class detection can have a low positive predictive value even with high sensitivity because the prior prevalence matters.

**133. What defines independence of events?**  
$P(A\cap B)=P(A)P(B)$. Pairwise independence of several events is not the same as mutual independence.

**134. Mutually exclusive versus independent?**  
Mutually exclusive events cannot occur together. If both have positive probability, they are dependent because their intersection has probability zero while the product is positive.

**135. What is expectation?**  
A probability-weighted average. Linearity of expectation does not require independence. An expected value need not be a possible individual outcome.

**136. What is random-variable variance?**  
$E[(X-E[X])^2]=E[X^2]-E[X]^2$ given finite second moments. The latter identity can suffer cancellation when used numerically for large means with small variance.

**137. How does covariance affect variance of a sum?**  
Variance of X+Y equals the sum of variances plus twice covariance. Portfolio-style diversification and combined metric uncertainty depend on this cross term.

**138. LLN versus CLT?**  
The law of large numbers concerns convergence of averages to expectation; a central limit theorem describes the distribution of suitably standardized sums. The familiar IID finite-variance CLT should not be blindly applied to dependent heavy-tailed observations.

**139. Which distributions should AI engineers know?**  
Bernoulli for binary outcomes, categorical for token labels, binomial for counts of successes, normal for many approximations, Poisson for event counts, exponential for waiting times under a constant rate, and uniform as a baseline. Each has assumptions.

**140. What does a z-score mean?**  
The distance from the mean in standard deviation units. Converting it into a normal tail probability assumes an appropriate normal model.

**141. Does standardization create Gaussian data?**  
No. It changes mean and standard deviation, not the underlying distribution's shape. Skewness and multimodality can persist.

**142. Does a massive dataset solve sampling bias?**  
No. More biased observations may yield a very precise estimate of the wrong population. Consider selection mechanisms, distribution shift and sampling weights.

**143. Statistical significance versus practical significance?**  
A small p-value can occur for a negligible effect with a large sample. Report effect sizes, uncertainty and real deployment costs.

**144. Interpret a frequentist 95% confidence interval.**  
The interval-producing procedure covers the fixed true parameter in 95% of repeated experiments under its assumptions. It is not a posterior probability statement about this realized interval.

**145. What is a p-value?**  
Under the null model, the probability of a test statistic at least as extreme as observed, in the specified direction(s). It is neither the probability the null is true nor the probability results occurred by chance.

**146. Should outliers always be removed?**  
No. They may be valid rare cases important to production. Investigate provenance and use robust estimators when justified. Define exclusion rules before evaluating hypotheses when possible.

**147. Why does missingness mechanism matter?**  
MCAR means missingness is independent of observed and unobserved data; MAR means conditional on observed information it does not depend on missing values; MNAR means additional dependence on unobserved values remains. Different assumptions justify different methods.

**148. Why is accuracy misleading on imbalanced tasks?**  
Predicting the majority class can achieve high accuracy while missing rare positives. Use precision, recall, F1, PR-AUC, calibration and error costs appropriate to the application.

**149. What is the bias–variance trade-off?**  
For squared-error prediction, expected error decomposes into irreducible noise, squared bias and variance under standard assumptions. Model complexity interacts with sample size, regularization and learning algorithm; test results are the evidence.

**150. What is data leakage?**  
Training or selection procedures use information unavailable at real prediction time. Fit transforms such as scalers and PCA solely on training splits; use temporal/group splits when appropriate and reserve test data for final evaluation.

## PCA, projections and spectral learning: 151–175

**151. Is PCA supervised?**  
Classical PCA is unsupervised because it uses feature geometry without outcome labels. It finds variance-preserving directions rather than task-optimized directions.

**152. What does PCA maximize?**  
Variance of projected centered data subject to unit length and orthogonality constraints. Maximizing variance without a unit-norm constraint would allow unbounded rescaling.

**153. How are successive components chosen?**  
The first unit direction maximizes variance; later directions maximize remaining variance while orthogonal to previous directions. All k directions jointly maximize total projected variance.

**154. Are PCA components orthogonal or independent?**  
Directions may be chosen orthonormal. Their sample scores are uncorrelated, not necessarily statistically independent. Independence requires additional assumptions or a different objective.

**155. What do PCA eigenvalues represent?**  
They are variances along unit principal directions. Because covariance is PSD, they are nonnegative in exact arithmetic; tiny negative computed values may indicate rounding.

**156. What do eigenvectors represent in PCA?**  
Feature-space directions (loadings), not individual observations. Each projected observation has a score in these component coordinates.

**157. Why center PCA?**  
Variance is around the mean. Uncentered SVD captures second moments around the origin, potentially emphasizing the mean offset rather than variation.

**158. Is centering enough?**  
Depends. If feature units differ and comparable feature influence is desirable, standardize first. Do not standardize automatically when absolute variation has meaningful units; constant features require a policy.

**159. Covariance versus correlation PCA?**  
Correlation PCA is PCA on standardized features. Different scaling weights directions differently and changes components. Explain the choice according to the task.

**160. Does explained variance measure downstream accuracy?**  
No. It is a variance ratio. A small discarded direction might contain all class-discriminating information. Retrieval and prediction quality must be measured separately.

**161. How do you choose k?**  
Use cumulative variance, a scree plot, held-out task performance and resource budget. A 95% threshold is a heuristic, not a universal optimal rule.

**162. Why is PCA sensitive to outliers?**  
Covariance uses squared deviations, so extreme points can dominate principal directions. A robust approach requires its own statistical assumptions and validation.

**163. What is PCA's nonlinear limitation?**  
A linear subspace cannot unfold a curved manifold. Kernel PCA and nonlinear autoencoders can model different structures but have extra complexity and generalization concerns.

**164. Why can PCA eigenvector signs change across runs?**  
If v is an eigenvector, −v is the same geometric axis. Component coordinates flip signs consistently. Sign ambiguity is not a correctness error.

**165. What happens with repeated eigenvalues?**  
The principal subspace may be well-defined while individual axes within it are not. Near-degenerate eigenvalues can also cause unstable axis directions. Compare subspaces or projection matrices rather than coordinate signs.

**166. How is PCA computed by SVD?**  
Take SVD of centered data $X_c=USV^T$. Top right singular vectors span the principal subspace. Scores are $X_cV_k=U_kS_k$.

**167. What is the covariance eigenvalue–singular value relation?**  
Using sample covariance, eigenvalues are $s_i^2/(n-1)$. Derive it by substituting SVD into $X_c^TX_c/(n-1)$.

**168. How do you project into PCA coordinates?**  
Store the training mean μ and top orthonormal components W. For new row-oriented samples, transform via $(X-\mu)W$. Use the same training scaler if standardization was performed.

**169. How do you reconstruct original features?**  
$\hat X=ZW^T+\mu$ for centered covariance PCA. If standardized first, also invert the standardization. Reconstruction is exact on the retained subspace, otherwise approximate.

**170. What is discarded reconstruction energy?**  
For k retained axes, total squared Frobenius reconstruction error is the sum of omitted squared singular values. Average per sample depends on denominator; explain the convention before reporting an error.

**171. Why are maximum variance and minimum reconstruction error equivalent?**  
Orthogonal projection splits data energy into captured and residual parts. Total centered energy is fixed, so maximizing captured energy minimizes residual squared energy.

**172. PCA versus feature selection?**  
PCA produces new feature combinations; feature selection keeps original columns. The latter may preserve interpretability and avoid dense transforms.

**173. Can PCA worsen performance?**  
Yes. It may remove predictive signals, distort distance geometry or introduce deployment scaling errors. Fit on training data and compare downstream metrics at multiple dimensions.

**174. Is high variance equivalent to important information?**  
No. Consider a large nuisance variable and a tiny feature that perfectly predicts a label. The highest-variance PCA component may be the nuisance variable.

**175. How can PCA scale to huge matrices?**  
Use thin or randomized SVD, iterative methods, or incremental/streaming variants as appropriate. Check residual error, component stability, memory and downstream metrics. Rank of centered data is at most min(n−1,d).

## Advanced ML and LLM mathematics: 176–200

**176. How do neural layers combine mathematics?**  
An affine map $Wx+b$ followed by activation creates a composable function. Stacking only affine maps collapses into one affine map; nonlinearities create richer representational capacity.

**177. Backpropagation versus optimization?**  
Backprop computes gradients through the graph. An optimizer turns gradients and state into parameter updates. The same gradient can be used by SGD, AdamW or another optimizer.

**178. What happens during forward and backward passes?**  
Forward computes activations, logits and loss. Backward propagates sensitivities and computes gradients; saved activations consume memory, so checkpointing trades recomputation for memory.

**179. What does softmax do?**  
It maps finite logits to positive probabilities summing to one. It compares logits relative to each other, not independently. Numerical implementations can underflow small probabilities to zero.

**180. Why subtract the maximum in softmax?**  
Softmax is invariant to a common additive constant. Subtracting the maximum bounds the largest exponential by one and avoids overflow while preserving the exact distribution.

**181. What is cross-entropy?**  
$H(p,q)=-\sum_i p_i\ln q_i$. It measures expected negative log likelihood of q under p. With a one-hot target it becomes the negative log probability of the correct class.

**182. Logits versus probabilities?**  
Logits are unnormalized real scores, defined up to common translation for softmax; probabilities are nonnegative and normalized. Temperature changes logit scale and therefore confidence.

**183. What is log-sum-exp?**  
$\ln\sum_i e^{z_i}$, computed stably as $m+\ln\sum_i e^{z_i-m}$ with m=max(z). Handle all-masked or all-negative-infinity rows separately to avoid NaNs.

**184. Why can sigmoid saturate?**  
Its derivative is $s(1-s)$, bounded by 1/4 and approaching zero for extreme inputs. Stacking many such derivatives can attenuate gradient flow.

**185. What is a dead ReLU?**  
For negative inputs, ReLU's derivative is zero. A unit that stays negative across all relevant training inputs may cease receiving useful gradient. The derivative at zero is not classically defined; libraries choose a convention.

**186. How is GELU different from ReLU?**  
GELU is $x\Phi(x)$, smooth and not a hard threshold. Its derivative is $\Phi(x)+x\phi(x)$. It smoothly gates inputs; activation selection depends on architecture and deployment kernels.

**187. LayerNorm versus BatchNorm?**  
LayerNorm computes statistics across the specified feature axes for one sample/token; BatchNorm uses batch/channel conventions and usually running statistics in inference. RMSNorm scales by root mean square without subtracting the mean.

**188. Why do residual connections help?**  
For $y=x+F(x)$, the Jacobian is $I+J_F$. The identity path improves signal propagation, but cancellation, poor scaling or ill-conditioned branches can still cause issues.

**189. What is scaled dot-product attention?**  
$\operatorname{softmax}(QK^T/\sqrt{d_k}+M)V$, where the mask M adds negative infinity to forbidden pairs. The dot products compare learned query/key vectors, and the output combines values.

**190. Why divide by √dₖ?**  
If independent q and k components have zero mean and unit variance, their dot product has variance dₖ. Dividing by its standard deviation stabilizes logit scale and reduces saturation risk. This is a motivation, not a guarantee for learned correlated activations.

**191. Along which axis is attention normalized?**  
For each query and head, over permitted key positions. The weights of each valid row sum to one. For an all-masked row, the implementation must define behavior rather than rely on ordinary softmax.

**192. Why use a causal mask?**  
For autoregressive training, queries at position t are forbidden to use keys after t. Otherwise future-token leakage breaks the intended next-token factorization.

**193. What do multiple attention heads do?**  
Separate learned projections map tokens into different subspaces and independently aggregate values, then concatenate/project outputs. Heads are not guaranteed to learn unique or human-interpretable relationships.

**194. Why add positions to self-attention?**  
Without position-dependent signals or masks, self-attention is permutation-equivariant. Positional embeddings, relative biases and RoPE enable order-sensitive processing; causal masks also break arbitrary permutation symmetry.

**195. How does RoPE work?**  
It rotates query/key coordinate pairs with position-dependent angles. The identity $R_m^TR_n=R_{n-m}$ makes a rotated dot product depend on relative offsets. Rotation preserves Euclidean norm.

**196. Are embedding coordinates meaningful independently?**  
Not necessarily. The learned embedding space is shaped by the objective, data, normalization and model. Orthogonal transformations preserve dot products and distances; individual coordinates may be non-identifiable.

**197. What is contrastive learning?**  
It learns representations by adjusting relative similarity of selected positive and negative pairs. InfoNCE is a normalized classification objective over candidate keys. False negatives, temperature and sampling matter.

**198. Is KL divergence a metric?**  
No. It is nonnegative under usual conditions, zero when distributions coincide almost everywhere, asymmetric and does not generally obey the triangle inequality. If Q assigns zero probability where P has positive mass, KL(P||Q) is infinite.

**199. What is entropy?**  
Expected negative log probability, a measure of uncertainty for a discrete distribution. Uniform probabilities maximize entropy over a fixed finite support; units depend on the log base. Differential entropy follows different properties.

**200. Why does numerical precision affect AI engineering?**  
FP16 has a narrower exponent range than BF16; BF16 has fewer fraction bits. Mixed precision must manage overflow, underflow, rounding and accumulation. A mathematically equivalent fusion or reordering can change results due to non-associativity of floating-point arithmetic.

---

# 3. Fifty additional senior-level interview gaps — questions 201–250

## Algebra, matrix calculus and probability foundations

**201. What are PSD and PD matrices, and why do they matter?**  
For symmetric A, positive semidefinite means $x^TAx\ge0$ for every x; positive definite means strictly positive for every nonzero x. Equivalently eigenvalues are nonnegative or positive. Covariance and Gram matrices are PSD; ridge regularization can make a PSD system PD.

**202. What are Cauchy–Schwarz and the triangle inequality?**  
$|u^Tv|\le\|u\|\|v\|$ and $\|u+v\|\le\|u\|+\|v\|$. They justify cosine's range, gradient directional bounds, and error estimates. Equality in Cauchy–Schwarz occurs for linearly dependent real vectors (including zero).

**203. What are spectral and Frobenius norms?**  
The spectral norm is the largest singular value and measures maximum Euclidean amplification. Frobenius norm is the square root of the sum of squared entries, also the square root of the sum of squared singular values. Do not confuse either with a maximum entry norm.

**204. What is the Moore–Penrose pseudoinverse?**  
$A^+=VS^+U^T$ from SVD, reciprocating nonzero singular values and leaving zeros as zeros. $A^+b$ is the minimum-norm least-squares solution. Small singular values amplify noise; truncated SVD or damping can stabilize it.

**205. How do LU, QR and Cholesky differ?**  
Pivoted LU factors a general square matrix, QR factors a matrix into an orthogonal or orthonormal factor and triangular factor, and Cholesky factors a symmetric PD matrix as $LL^T$. QR is useful for least squares; Cholesky is efficient for well-conditioned PD systems. Do not apply Cholesky blindly to indefinite matrices.

**206. What is a Rayleigh quotient?**  
$R_A(x)=x^TAx/(x^Tx)$ for nonzero x. For real symmetric A it lies between the smallest and largest eigenvalues. Maximization yields a top eigen-direction. PCA is a Rayleigh-quotient problem.

**207. How does power iteration find a dominant eigenvector?**  
Repeatedly compute $v\leftarrow Av/\|Av\|$. Under a unique largest-magnitude eigenvalue, an initial vector with a component in the corresponding direction and suitable diagonalizability conditions, it converges in direction (sign may alternate). Convergence depends on the spectral gap.

**208. How does PageRank use an eigenvector?**  
For column-stochastic link matrix M (including a defined dangling-node rule), damping d in (0,1), and uniform teleportation, $r=dMr+(1-d)\mathbf1/N$. The combined transition matrix is positive and has a unique stationary probability vector. Power iteration solves the fixed point, not a supervised classification task.

**209. Why is the Kronecker product useful?**  
It builds a structured block matrix $A\otimes B$. Its relationship with vectorization expresses linear operations on matrix-shaped variables, and Kronecker-factorized curvature approximations can reduce memory. It is distinct from Hadamard (elementwise) and ordinary matrix products.

**210. What is a function-space inner product?**  
For real square-integrable functions, $\langle f,g\rangle=\int fg$ (with a specified measure). For square-integrable random variables use $E[XY]$. Covariance equals the inner product of centered random variables; it is not positive definite on all random variables because constants have zero centered norm.

**211. What is a probability mass function versus density?**  
PMF gives discrete point probabilities that sum to one. PDF integrates to one; its value can exceed one, and point probabilities for a continuous density are zero. CDF $F(x)=P(X\le x)$ applies to either case.

**212. Why do expectation and integration matter in ML?**  
Population risk is $E[L]$, the integral or sum of a loss against the data distribution. Training estimates it using samples; a finite training objective is not identical to population risk. The integral of a density over an event gives its probability.

**213. What are marginalization and conditioning?**  
Marginalization sums or integrates out variables from a joint distribution. Conditioning fixes observed evidence and renormalizes. For LLMs, conditional distributions over next tokens factor the joint sequence probability.

**214. What is the law of total expectation?**  
$E[X]=E[E[X|Y]]$ under integrability. Total variance separates within-group and between-group variability: $\operatorname{Var}(X)=E[\operatorname{Var}(X|Y)]+\operatorname{Var}(E[X|Y])$. It is useful for diagnosing heterogeneous evaluation sets.

**215. MLE versus MAP?**  
Maximum likelihood maximizes data likelihood; maximum a posteriori additionally uses the log prior. For Gaussian noise and a Gaussian weight prior, MAP yields a squared-error objective plus L2 penalty with a coefficient determined by variances. A MAP estimate is not the whole posterior distribution.

**216. Why is Gaussian noise connected to MSE?**  
If errors are independent Gaussian with common fixed variance, maximizing likelihood is equivalent to minimizing squared residuals because the negative log likelihood is a constant plus SSE divided by twice variance. Heavy-tailed or heteroscedastic noise may favor other objectives.

**217. What is a likelihood versus probability?**  
Likelihood treats observed data as fixed and a model parameter as variable. It need not integrate to one over parameters. A posterior distribution combines likelihood and prior and is normalized over parameters.

**218. What is the standard error of the mean?**  
For IID observations with finite variance it is $\sigma/\sqrt n$, estimated by $s/\sqrt n$. More observations reduce sampling uncertainty at a square-root rate. Correlation reduces effective sample size, so treating repeated samples as independent can overstate certainty.

**219. What is a bootstrap confidence interval?**  
Resample the observations (or appropriate clusters/blocks) with replacement, recompute the statistic and use a suitable interval method. Ordinary IID bootstrap is not appropriate for every dependent or extreme-tail statistic. Paired comparisons should resample paired units.

**220. What is Type I versus Type II error?**  
Type I is rejecting a true null, controlled by significance level under test assumptions. Type II is failing to reject a false null at a specified alternative. Power is one minus Type II error. Multiple hypothesis testing increases false-positive risk.

## Optimization, matrix derivatives and model evaluation

**221. What are convexity, smoothness and Lipschitz continuity?**  
Convexity constrains function shape; L-smoothness bounds gradient changes; Lipschitz continuity of a function bounds output changes. These are distinct. For an L-smooth objective, descent lemma bounds the effect of a gradient step.

**222. How does a quadratic show the effect of condition number on optimization?**  
On $L=\frac12x^TAx$, PD A, updates multiply eigen-coordinates by $1-\eta\lambda_i$. A large ratio between extreme eigenvalues makes movement along some directions much slower than others. Preconditioning aims to reduce this disparity.

**223. Why use Hessian-vector products?**  
Full Hessian has O(p²) entries for p parameters; a Hessian-vector product computes curvature along one vector without materializing it. Autodiff can differentiate a gradient-vector inner product. Use it for curvature diagnostics or iterative second-order solvers.

**224. What are forward-mode and reverse-mode autodiff?**  
Forward mode computes JVP ($Jv$), useful for relatively few input directions. Reverse mode computes VJP ($J^Tu$ in column notation), useful for scalar losses and many parameters. Storing the full Jacobian is generally unnecessary.

**225. Derive the matrix gradient of a linear layer.**  
For row-batched $Z=XW+B$, upstream gradient G with shape of Z, $\nabla_W L=X^TG$, $\nabla_X L=GW^T$, and the broadcast bias gradient sums G over batch axes. Expressing gradients with shapes prevents transpose errors.

**226. What are KKT conditions?**  
For minimizing f subject to inequalities $g_i\le0$ and equalities $h_j=0$, stationarity, primal feasibility, dual feasibility ($\lambda_i\ge0$), and complementary slackness ($\lambda_ig_i=0$) are KKT. They are necessary under suitable constraint qualifications and sufficient for appropriate convex problems.

**227. Lagrange multipliers versus penalties?**  
Equality-constrained stationarity introduces multipliers to enforce constraints. Penalties modify the objective and may only approximately enforce constraints at finite strength. Lagrange multipliers do not automatically guarantee global optimality in nonconvex problems.

**228. What is Gauss–Newton?**  
For $r=y-f(\theta)$ and J the model-output Jacobian, minimize the linearized residual $r-J\Delta$. Solve $J^TJ\Delta=J^Tr$. It drops residual-weighted second derivatives; Levenberg–Marquardt adds damping. Use stable solvers instead of explicit inverses.

**229. What is the ridge solution and why can it help?**  
Minimizing $\|Xw-y\|^2+\lambda\|w\|^2$ yields $(X^TX+\lambda I)w=X^Ty$. With positive λ all directions gain curvature, including null directions; usually intercept is not penalized. Ridge improves conditioning at the expense of bias.

**230. How do logistic regression and log-odds relate?**  
Binary probability is $p=\sigma(w^Tx+b)$; log odds $\ln(p/(1-p))$ is linear in features. Binary cross-entropy's derivative with respect to logit is p−y. The output is not guaranteed calibrated in distribution shift.

**231. Why is accuracy insufficient to diagnose a classifier?**  
Accuracy averages correct decisions and may obscure subgroup failures and false-negative costs. Compute a confusion matrix; analyze precision, recall, F1, ROC-AUC and PR-AUC with a defined threshold or ranking interpretation.

**232. What is calibration?**  
If predictions with probability approximately p are correct about p fraction of the time, they are calibrated in that sense. Accuracy and calibration are different. A reliability diagram, Brier score or log loss can evaluate probability quality; ECE depends on binning.

**233. Why compare models on paired test inputs?**  
For two models evaluated on the same prompts, their errors are correlated. Estimating uncertainty of paired differences can be more informative than treating two means as independent. Bootstrap prompts or groups, preserving pairing; control for repeated trials and stochastic decoding.

**234. What is perplexity?**  
Perplexity is exponential of mean token negative log-likelihood using natural logs. It must be compared under consistent tokenization, masking, data and scoring conventions. Lower perplexity is not automatically better reasoning or user preference.

**235. What is cross-validation's purpose?**  
Estimate generalization across splits while tuning. Avoid using final test performance to select hyperparameters. Group-related observations together and respect temporal ordering. For nested selection, use separate inner and outer evaluation loops.

## Numerics, attention and systems mathematics

**236. What is machine epsilon?**  
The spacing between 1 and the next representable value in a floating-point format (one common definition). Unit roundoff for rounding to nearest is roughly half that spacing. FP32 has 23 explicit fraction bits and epsilon $2^{-23}$; BF16 has 7 and FP16 has 10.

**237. Why is float summation non-associative?**  
Each addition rounds. Adding a small number to a large number can erase it before a later cancellation. Parallel reductions can change order and results. Pairwise or compensated sums and higher-precision accumulation reduce some error.

**238. What is catastrophic cancellation?**  
Subtracting nearby rounded values may leave a result dominated by previous rounding errors. Computing variance as mean(x²)−mean(x)² is vulnerable when the mean is large relative to spread. Centered two-pass or Welford-style variance is more stable.

**239. How do FP32, FP16 and BF16 compare?**  
Their exponent/fraction bit counts are 8/23, 5/10 and 8/7 respectively (plus sign bit). BF16 has a wider exponent range than FP16 at the expense of precision. FP32 accumulation and loss scaling where necessary can help, but exact hardware behavior must be verified.

**240. What is quantization mathematically?**  
Affine quantization maps real x to integer $q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{min},q_{max})$, with scale s>0 and integer zero-point z; dequantization approximates x by $s(q-z)$. Rounding and clipping errors differ. Per-channel/group scales often improve fidelity at metadata and kernel cost.

**241. Why can an outlier ruin low-bit quantization?**  
A large maximum can widen scale, giving much coarser bins for common values. Clipping may reduce average error while sacrificing rare extremes; per-channel/group-wise schemes relieve global range constraints. Validate layer outputs and end-task quality, not weight MSE alone.

**242. What is a matrix multiplication accumulator?**  
Integer dot products sum products that may require many more bits than operands. For signed symmetric int8 weights/activations with magnitude ≤127, an n-term sum is bounded by $n\times127^2$. Bias, zero-point compensation and accumulation length change bounds. Verify backend saturation/overflow semantics.

**243. What is online softmax?**  
Maintain running maximum m and scaled sum l. When a new block raises maximum to m', rescale the old sum by $e^{m-m'}$ and add the block terms. The same rescaling applies to the weighted-value numerator. It enables exact-within-rounding blockwise attention without storing the entire score matrix.

**244. What are the shapes and costs of attention?**  
Per head, Q is $t_q\times d_k$, K is $t_k\times d_k$, V is $t_k\times d_v$. Score shape is $t_q\times t_k$. Dense score/value work is about $2t_qt_k(d_k+d_v)$ FLOPs, excluding projections and softmax. Full self-attention has quadratic sequence-length work, even with tiled memory-efficient kernels.

**245. What is KV-cache memory?**  
For a dense uniform decoder cache with B sequences, T cached tokens each, L layers, h_kv KV heads, head dimension d and b bytes per element, K and V total $2BTLh_{kv}db$ bytes. Grouped-query attention reduces KV-head count. Real allocation includes padding, paging, metadata, sharding and architecture exceptions.

**246. Why can inference be memory-bandwidth bound?**  
Arithmetic intensity is operations per byte moved. Under a roofline approximation attainable throughput is bounded by the smaller of compute peak and memory bandwidth times intensity. Low-batch autoregressive decoding can repeatedly read large weights with little reuse; batching increases reuse but adds latency and cache pressure.

**247. What is Amdahl's law for CPU/NPU splitting?**  
If fraction f of original time improves by factor s, ideal speedup is $1/((1-f)+f/s)$. Device transfer and synchronization can erase gains. Benchmark end-to-end rather than claiming speed from accelerator kernel time alone.

**248. Why is LoRA low rank?**  
A frozen matrix W receives update $\Delta W=BA$ with B shape d_out×r and A shape r×d_in, so rank is at most r. Trainable parameters are r(d_in+d_out), plus any other explicitly trained values. Rank controls capacity, not a guaranteed quality level.

**249. Why does distillation use temperature and KL?**  
Teacher/student softmax at temperature T can expose relative class probabilities. Common distillation objectives use $T^2D_{KL}(p_T\|q_T)$ together with supervised loss, where the T² factor compensates for gradient scaling in typical settings. Teacher quality and domain alignment matter.

**250. DPO versus SFT versus RLHF — what is the mathematical difference?**  
SFT minimizes negative log likelihood of demonstrations. DPO uses preferred/rejected response pairs and a reference-policy-relative log-probability difference inside a logistic loss. A common KL-regularized RLHF formulation maximizes expected reward minus β KL to a reference. They optimize different signals; preference quality, evaluation, reference policy and distribution shift remain critical.

---

# 4. Separate formula-only bank — 201 must-remember entries

> Read this section independently for rapid revision. Each entry contains the essential equation and, where necessary, its domain or assumptions. Symbols may be reused locally. SPD = symmetric positive definite; PSD = positive semidefinite. $S$ denotes a diagonal singular-value matrix, $C$ covariance, $\Sigma$ a covariance parameter when appropriate; vector divisions and squares in Adam are elementwise.

## 4.1 Linear algebra (1–45)

1. **L1 norm:** $\lVert x\rVert_1=\sum_i |x_i|$.
2. **L2 norm:** $\lVert x\rVert_2=\sqrt{\sum_i x_i^2}$.
3. **Squared Euclidean norm:** $\lVert x\rVert_2^2=x^Tx$.
4. **Infinity norm:** $\lVert x\rVert_\infty=\max_i|x_i|$.
5. **Lp norm:** $\lVert x\rVert_p=(\sum_i |x_i|^p)^{1/p}$, $p\ge1$.
6. **Dot product:** $a^Tb=\sum_i a_ib_i=\lVert a\rVert\lVert b\rVert\cos\phi$.
7. **Cosine similarity:** $s(a,b)=a^Tb/(\lVert a\rVert\lVert b\rVert)$, nonzero vectors.
8. **Euclidean distance:** $d_2(a,b)=\lVert a-b\rVert_2$.
9. **Manhattan distance:** $d_1(a,b)=\sum_i |a_i-b_i|$.
10. **Minkowski distance:** $d_p(a,b)=(\sum_i|a_i-b_i|^p)^{1/p}$, $p\ge1$.
11. **Unit normalization:** $\hat x=x/\lVert x\rVert_2$, $x\ne0$.
12. **Orthogonality:** $a^Tb=0$.
13. **Cauchy–Schwarz:** $|a^Tb|\le\lVert a\rVert_2\lVert b\rVert_2$.
14. **Triangle inequality:** $\lVert a+b\rVert\le\lVert a\rVert+\lVert b\rVert$.
15. **Unit-vector Euclidean/cosine identity:** $\lVert a-b\rVert_2^2=2(1-a^Tb)$ if both unit length.
16. **Linear combination:** $x=\sum_i c_iv_i=Vc$.
17. **Independence:** $Vc=0\Rightarrow c=0$.
18. **Rank-nullity:** $\operatorname{rank}(A)+\operatorname{nullity}(A)=n$, $A\in\mathbb R^{m\times n}$.
19. **Coordinate conversion:** $x=B[x]_B$, $[x]_B=B^{-1}x$.
20. **Operator change of basis:** $A_B=B^{-1}AB$.
21. **Matrix multiplication:** $(AB)_{ij}=\sum_k A_{ik}B_{kj}$; Einstein $C_{ij}=A_{ik}B_{kj}$.
22. **Transpose product:** $(AB)^T=B^TA^T$.
23. **Inverse product:** $(AB)^{-1}=B^{-1}A^{-1}$ (invertible square factors).
24. **Determinant (2×2):** $\det A=ad-bc$ for rows $(a,b),(c,d)$.
25. **Inverse (2×2):** $A^{-1}=\frac1{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}$, nonzero determinant.
26. **Determinant properties:** $\det(AB)=\det A\det B$, $\det A^T=\det A$, $\det A^{-1}=1/\det A$.
27. **General inverse:** $A^{-1}=\operatorname{adj}(A)/\det A$, nonsingular A.
28. **Linear and affine maps:** $T(x)=Ax$; $F(x)=Ax+b$.
29. **Orthogonal matrix:** $Q^TQ=QQ^T=I$, $Q^{-1}=Q^T$.
30. **Scalar-coordinate projection:** $c=(b^Ta)/(b^Tb)$; $\operatorname{proj}_b(a)=cb$, $b\ne0$.
31. **Subspace projection:** $P=A(A^TA)^{-1}A^T=AA^+$; first equality requires full column rank.
32. **Orthonormal projection:** $P=QQ^T$, $P^T=P$, $P^2=P$, $Q^T(x-Px)=0$.
33. **Gram–Schmidt:** $u_k=v_k-\sum_{j<k}\frac{u_j^Tv_k}{u_j^Tu_j}u_j$, $q_k=u_k/\lVert u_k\rVert$.
34. **Eigenvalue:** $Av=\lambda v$, $v\ne0$, $\det(A-\lambda I)=0$.
35. **Diagonalization:** $A=PDP^{-1}$ if full eigenbasis exists; $A^j=PD^jP^{-1}$.
36. **Spectral theorem:** $A=Q\Lambda Q^T$ for real symmetric A.
37. **Trace/determinant from eigenvalues:** $\operatorname{tr}A=\sum_i\lambda_i$, $\det A=\prod_i\lambda_i$.
38. **SVD:** $A=USV^T$, $s_i=\sqrt{\lambda_i(A^TA)}\ge0$ (usual singular values).
39. **Rank and best rank-k truncation:** $\operatorname{rank} A=\#\{i:s_i>0\}$; $A_k=U_kS_kV_k^T$.
40. **Truncation errors:** $\lVert A-A_k\rVert_F^2=\sum_{i>k}s_i^2$, $\lVert A-A_k\rVert_2=s_{k+1}$ when $k<\operatorname{rank} A$ (otherwise zero).
41. **Matrix norms:** $\lVert A\rVert_F=\sqrt{\sum_{ij}A_{ij}^2}$; $\lVert A\rVert_2=s_{max}$.
42. **Condition number:** $\kappa_2(A)=\lVert A\rVert_2\lVert A^{-1}\rVert_2=s_{max}/s_{min}$ (nonsingular square A).
43. **Pseudoinverse:** $A^+=VS^+U^T$.
44. **Rayleigh quotient and PSD:** $R_A(x)=x^TAx/(x^Tx)$; $A\succeq0\iff x^TAx\ge0$ for symmetric A.
45. **Factorizations and PageRank:** $PA=LU$, $A=QR$, $A=LL^T$ (SPD); $r=dMr+(1-d)\mathbf1/N$.

## 4.2 Calculus and differentiation (46–78)

46. **Derivative definition:** $f'(x)=\lim_{h\to0}[f(x+h)-f(x)]/h$.
47. **Constant/sum rules:** $(c)'=0$, $(u+v)'=u'+v'$.
48. **Power rule:** $(x^a)'=ax^{a-1}$ (where defined).
49. **Exponential:** $(e^x)'=e^x$, $(a^x)'=a^x\ln a$, $a>0$.
50. **Logarithm:** $(\ln x)'=1/x$, $(\log_a x)'=1/(x\ln a)$, $x>0$, $a>0$, $a\ne1$.
51. **Trigonometric:** $(\sin x)'=\cos x$, $(\cos x)'=-\sin x$, $(\tan x)'=\sec^2 x$.
52. **Product rule:** $(uv)'=u'v+uv'$.
53. **Quotient rule:** $(u/v)'=(u'v-uv')/v^2$, $v\ne0$.
54. **Chain rule:** $d f(g(x))/dx=f'(g(x))g'(x)$.
55. **Fundamental theorem of calculus:** $\frac d{dx}\int_a^x f(t)dt=f(x)$ for continuous f; $\int_a^b F'(x)dx=F(b)-F(a)$ under usual smoothness.
56. **Power integration:** $\int x^a dx=x^{a+1}/(a+1)+C$, $a\ne-1$; $\int dx/x=\ln|x|+C$.
57. **Integration by parts:** $\int u\,dv=uv-\int v\,du$.
58. **Gradient:** $\nabla f=(\partial f/\partial x_1,\ldots,\partial f/\partial x_n)^T$.
59. **Directional derivative:** $D_uf=\nabla f^Tu$ for unit u.
60. **Jacobian:** $J_{ij}=\partial f_i/\partial x_j$, shape m×n.
61. **Hessian:** $H_{ij}=\partial^2 f/\partial x_i\partial x_j$.
62. **Two-variable stationary test:** $D=f_{xx}f_{yy}-f_{xy}^2$; $D>0,f_{xx}>0$ minimum, $D>0,f_{xx}<0$ maximum, $D<0$ saddle; $D=0$ inconclusive (smoothness assumed).
63. **Total derivative:** $dz/dt=f_x\,dx/dt+f_y\,dy/dt$ for $z=f(x(t),y(t))$.
64. **Jacobian composition:** $J_{f\circ g}=J_fJ_g$.
65. **Reverse-mode gradient:** $\nabla_x L=J_g^T\nabla_yL$, $y=g(x)$.
66. **Linearization:** $f(x+h)\approx f(x)+\nabla f(x)^Th$.
67. **Second-order multivariate Taylor:** $f(x+h)\approx f(x)+\nabla f(x)^Th+\tfrac12h^T H(x)h$.
68. **Taylor polynomial:** $T_k(x)=\sum_{j=0}^k f^{(j)}(a)(x-a)^j/j!$; infinite equality requires convergence to f.
69. **Maclaurin examples:** $e^x=\sum_{j\ge0}x^j/j!$; $\ln(1+x)=\sum_{j\ge1}(-1)^{j+1}x^j/j$ for $|x|<1$.
70. **Linear gradient:** $\nabla_x(a^Tx)=a$.
71. **Squared norm gradient:** $\nabla_x\lVert x\rVert_2^2=2x$.
72. **Quadratic gradient:** $\nabla_x(x^TAx)=(A+A^T)x$; symmetric A gives $2Ax$.
73. **Least-squares gradient/Hessian:** $\nabla_x\tfrac12\lVert Ax-b\rVert^2=A^T(Ax-b)$; $H=A^TA$.
74. **Log-determinant:** $\nabla_X\ln\det X=X^{-T}$ for invertible real X with positive determinant.
75. **Trace differential:** $d\operatorname{tr}(AB)=\operatorname{tr}(dA\,B)+\operatorname{tr}(A\,dB)$.
76. **Matrix inverse differential:** $d(A^{-1})=-A^{-1}(dA)A^{-1}$.
77. **Linear layer batch gradients:** $Z=XW+\mathbf1b^T$; $\nabla_W L=X^TG$, $\nabla_X L=GW^T$, $\nabla_b L=G^T\mathbf1$, $G=\nabla_ZL$.
78. **Central directional finite difference/HVP:** $[f(x+hu)-f(x-hu)]/(2h)\approx\nabla f^Tu$; $Hv=\nabla_x(\nabla f^Tv)$ for constant v.

## 4.3 Optimization and regression (79–106)

79. **Gradient descent:** $\theta_{t+1}=\theta_t-\eta_t\nabla L(\theta_t)$.
80. **Mini-batch gradient:** $g=\frac1{|B|}\sum_{i\in B}\nabla_\theta\ell_i$.
81. **Momentum (one convention):** $v_t=\beta v_{t-1}+g_t$, $\theta_{t+1}=\theta_t-\eta v_t$.
82. **AdaGrad:** $s_t=s_{t-1}+g_t^2$, update $\theta\leftarrow\theta-\eta g_t/(\sqrt{s_t}+\epsilon)$.
83. **RMSProp:** $s_t=\beta s_{t-1}+(1-\beta)g_t^2$, update $\theta\leftarrow\theta-\eta g_t/(\sqrt{s_t}+\epsilon)$.
84. **Adam first moment:** $m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t$.
85. **Adam second moment:** $v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$.
86. **Adam bias correction:** $\hat m_t=m_t/(1-\beta_1^t)$, $\hat v_t=v_t/(1-\beta_2^t)$.
87. **Adam:** $\theta_t=\theta_{t-1}-\eta_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$.
88. **AdamW:** $\theta_t=(1-\eta_t\lambda)\theta_{t-1}-\eta_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ for a decayed parameter.
89. **Global gradient clipping:** $g'=g\min(1,c/\lVert g\rVert_2)$ if nonzero; zero stays zero.
90. **Regularized objective:** $L_{total}=L_{task}+\lambda R(\theta)$.
91. **Lasso/ridge penalties:** $R_1(w)=\sum_j|w_j|$, $R_2(w)=\lVert w\rVert_2^2$; $\partial |w|=[-1,1]$ at zero (subgradient).
92. **Convexity:** $f(tx+(1-t)y)\le tf(x)+(1-t)f(y)$, $t\in[0,1]$.
93. **L-smoothness:** $\lVert\nabla f(x)-\nabla f(y)\rVert\le L\lVert x-y\rVert$.
94. **Strong convexity:** $f(y)\ge f(x)+\nabla f(x)^T(y-x)+\tfrac m2\lVert y-x\rVert^2$, $m>0$.
95. **Descent lemma:** $f(y)\le f(x)+\nabla f(x)^T(y-x)+\tfrac L2\lVert y-x\rVert^2$ for L-smooth f.
96. **Quadratic GD stability:** $0<\eta<2/\lambda_{max}(A)$ for SPD quadratic with Hessian A.
97. **Newton update:** $H\Delta=-\nabla f$, $x_{new}=x+\Delta$ (nonsingular H; may require damping).
98. **Equality Lagrangian:** $\mathcal L(x,\lambda)=f(x)-\lambda(g(x)-c)$, $\nabla f=\lambda\nabla g$, $g=c$.
99. **KKT:** $\mathcal L=f+\sum_i\lambda_i g_i+\sum_j\nu_j h_j$; $\nabla_x\mathcal L=0$, $g_i\le0$, $h_j=0$, $\lambda_i\ge0$, $\lambda_i g_i=0$.
100. **Linear regression:** $\hat y_i=w^Tx_i+b$, $\hat y=X\beta$ with intercept column.
101. **Simple least-squares coefficients:** $w=\sum_i(x_i-\bar x)(y_i-\bar y)/\sum_i(x_i-\bar x)^2$, $b=\bar y-w\bar x$.
102. **MSE/MAE/RMSE:** $MSE=n^{-1}\sum_i(y_i-\hat y_i)^2$, $MAE=n^{-1}\sum_i|y_i-\hat y_i|$, $RMSE=\sqrt{MSE}$.
103. **OLS:** $X^TX\hat\beta=X^Ty$; $\hat\beta=(X^TX)^{-1}X^Ty$ if full column rank, otherwise minimum-norm $X^+y$.
104. **Ridge:** $(X^TX+\lambda I)w=X^Ty$ for $\lVert Xw-y\rVert^2+\lambda\lVert w\rVert^2$.
105. **Gauss–Newton/LM:** $r=y-f(\theta)$, $(J^TJ+\lambda I)\Delta=J^Tr$, $\theta_{new}=\theta+\Delta$, J prediction Jacobian; λ=0 for Gauss–Newton.
106. **Regression fit:** $R^2=1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$; $R^2_{adj}=1-(1-R^2)(n-1)/(n-p-1)$ for intercept model, p predictors, n>p+1.

## 4.4 Probability and statistics (107–146)

107. **Arithmetic/weighted means:** $\bar x=n^{-1}\sum_i x_i$, $\bar x_w=\sum_iw_ix_i/\sum_iw_i$ (nonzero sum).
108. **Population/sample variance:** $\sigma^2=N^{-1}\sum_i(x_i-\mu)^2$, $s^2=(n-1)^{-1}\sum_i(x_i-\bar x)^2$.
109. **Standard deviation:** $\sigma=\sqrt{\operatorname{Var}(X)}$.
110. **Sample covariance:** $s_{xy}=\sum_i(x_i-\bar x)(y_i-\bar y)/(n-1)$.
111. **Population covariance:** $\operatorname{Cov}(X,Y)=E[XY]-E[X]E[Y]$.
112. **Correlation:** $\rho=\operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$, positive finite standard deviations.
113. **Z-score/min–max:** $z=(x-\mu)/\sigma$, $x'=(x-x_{min})/(x_{max}-x_{min})$ (nonzero denominators).
114. **PMF/PDF normalization:** $\sum_xp(x)=1$ or $\int p(x)dx=1$; $p\ge0$.
115. **CDF:** $F_X(x)=P(X\le x)$; for continuous density $F_X(x)=\int_{-\infty}^x p(t)dt$.
116. **Expectation:** $E[g(X)]=\sum_x g(x)p(x)$ or $\int g(x)p(x)dx$.
117. **Expectation linearity:** $E[aX+bY+c]=aE[X]+bE[Y]+c$.
118. **Variance identity and scaling:** $\operatorname{Var}(X)=E[X^2]-E[X]^2$, $\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X)$.
119. **Variance of linear combination:** $\operatorname{Var}(aX+bY)=a^2\sigma_X^2+b^2\sigma_Y^2+2ab\operatorname{Cov}(X,Y)$.
120. **Vector covariance:** $C=E[(X-\mu)(X-\mu)^T]$, $\operatorname{Var}(w^TX)=w^TCw$.
121. **Complement and union:** $P(A^c)=1-P(A)$; $P(A\cup B)=P(A)+P(B)-P(A\cap B)$.
122. **Conditional:** $P(A|B)=P(A\cap B)/P(B)$, $P(B)>0$.
123. **Independence:** $P(A\cap B)=P(A)P(B)$.
124. **Bayes:** $P(A|B)=P(B|A)P(A)/P(B)$.
125. **Total probability:** $P(B)=\sum_iP(B|A_i)P(A_i)$ for partition with positive masses.
126. **Marginalization:** $p(x)=\sum_y p(x,y)$ or $p(x)=\int p(x,y)dy$.
127. **Total expectation/variance:** $E[X]=E[E[X|Y]]$, $\operatorname{Var}(X)=E[\operatorname{Var}(X|Y)]+\operatorname{Var}(E[X|Y])$.
128. **Joint factorization:** $p(x_1,\ldots,x_n)=\prod_t p(x_t|x_{<t})$.
129. **Bernoulli:** $P(X=x)=p^x(1-p)^{1-x}$ for x∈{0,1}; $E[X]=p$, $\operatorname{Var}(X)=p(1-p)$.
130. **Categorical:** $P(X=j)=p_j$, $\sum_jp_j=1$.
131. **Binomial:** $P(X=k)=\binom nk p^k(1-p)^{n-k}$, mean np, variance np(1-p).
132. **Poisson:** $P(X=k)=e^{-\lambda}\lambda^k/k!$, mean and variance λ.
133. **Uniform continuous:** $p(x)=1/(b-a)$ on [a,b], mean $(a+b)/2$, variance $(b-a)^2/12$.
134. **Exponential:** $p(x)=\lambda e^{-\lambda x}$ for x≥0, mean $1/\lambda$, variance $1/\lambda^2$.
135. **Normal:** $p(x)=(\sigma\sqrt{2\pi})^{-1}\exp[-(x-\mu)^2/(2\sigma^2)]$, $\sigma>0$.
136. **Multivariate normal:** $p(x)=(2\pi)^{-d/2}(\det C)^{-1/2}\exp[-\tfrac12(x-\mu)^TC^{-1}(x-\mu)]$, SPD C.
137. **Mahalanobis distance:** $d_C(x,y)=\sqrt{(x-y)^TC^{-1}(x-y)}$, SPD C.
138. **MLE:** $\hat\theta=\arg\max_\theta\sum_i\ln p_\theta(x_i)$ (IID likelihood).
139. **MAP:** $\hat\theta=\arg\max_\theta[\sum_i\ln p_\theta(x_i)+\ln p(\theta)]$.
140. **Gaussian regression NLL:** $L=n\ln(\sigma\sqrt{2\pi})+\frac1{2\sigma^2}\sum_i (y_i-f(x_i))^2$.
141. **LLN/CLT:** $\bar X_n\to\mu$ under appropriate assumptions; $\sqrt n(\bar X_n-\mu)/\sigma\Rightarrow N(0,1)$ for IID finite positive variance.
142. **SEM:** $SE(\bar X)=\sigma/\sqrt n\approx s/\sqrt n$ (IID).
143. **Mean confidence interval:** $\bar x\pm t_{n-1,1-\alpha/2}s/\sqrt n$ (exact for IID normal data).
144. **Two-sided z p-value:** $p=2[1-\Phi(|z|)]$ under standard-normal null statistic.
145. **Error rates and power:** $\alpha=P(\text{reject }H_0\mid H_0)$, $\beta=P(\text{fail to reject }H_0\mid H_1)$ at specified alternative, power $1-\beta$.
146. **Squared error decomposition:** $E[(Y-\hat f(x))^2]=\sigma_\epsilon^2+\operatorname{Bias}(\hat f(x))^2+\operatorname{Var}(\hat f(x))$ for conditional mean f, independent test noise.

## 4.5 PCA (147–158)

147. **Column means and centering:** $\mu=X^T\mathbf1/n$, $X_c=X-\mathbf1\mu^T$.
148. **Sample covariance matrix:** $C=X_c^TX_c/(n-1)$, $n>1$.
149. **PCA objective (one direction):** $\max_{w^Tw=1}w^TCw$.
150. **PCA stationarity:** $Cw=\lambda w$.
151. **PCA objective (k directions):** $\max_{W^TW=I_k}\operatorname{tr}(W^TCW)$.
152. **PCA coordinates:** $Z=X_cW$.
153. **PCA reconstructed matrix:** $\hat X=ZW^T+\mathbf1\mu^T$.
154. **Explained variance ratio:** $EVR_i=\lambda_i/\sum_j\lambda_j$ (positive total variance).
155. **Cumulative EVR:** $CEVR_k=\sum_{i=1}^k\lambda_i/\sum_j\lambda_j$.
156. **PCA via SVD:** $X_c=USV^T$, $C=VS^2V^T/(n-1)$ (thin notation), $W=V_k$, $\lambda_i=s_i^2/(n-1)$.
157. **Squared reconstruction loss:** $\lVert X-\hat X\rVert_F^2=\sum_{i>k}s_i^2=(n-1)\sum_{i>k}\lambda_i$.
158. **PCA whitening:** $Z_{white}=X_cW\Lambda_k^{-1/2}$ for strictly positive retained eigenvalues.

## 4.6 Neural networks, information theory and LLMs (159–190)

159. **Affine/activation:** $z=Wx+b$, $a=f(z)$.
160. **Sigmoid:** $\sigma(x)=1/(1+e^{-x})$, $\sigma'=\sigma(1-\sigma)$.
161. **Tanh:** $\tanh x=(e^x-e^{-x})/(e^x+e^{-x})$, $\tanh'=1-\tanh^2x$.
162. **ReLU:** $\max(0,x)$, derivative 1 for x>0 and 0 for x<0 (undefined at zero).
163. **GELU:** $x\Phi(x)$; derivative $\Phi(x)+x\phi(x)$.
164. **GELU tanh approximation:** $\frac{x}{2}[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]$.
165. **SiLU/SwiGLU:** $\operatorname{SiLU}(x)=x\sigma(x)$; gated FFN $W_o[\operatorname{SiLU}(W_gx)\odot W_ux]$ (biases omitted).
166. **Softmax:** $p_i=e^{z_i-m}/\sum_j e^{z_j-m}$, $m=\max_jz_j$.
167. **Log-sum-exp:** $\operatorname{LSE}(z)=m+\ln\sum_j e^{z_j-m}$ for finite logits.
168. **Softmax Jacobian:** $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$.
169. **Cross-entropy/NLL:** $H(p,q)=-\sum_i p_i\ln q_i$; one-hot $L=-\ln q_y=-z_y+\operatorname{LSE}(z)$.
170. **Softmax-CE gradient:** $\nabla_zL=q-p$, $\nabla_z^2L=\operatorname{diag}(q)-qq^T$ for normalized targets.
171. **Binary CE:** $L=-y\ln p-(1-y)\ln(1-p)$, $p=\sigma(z)$, $dL/dz=p-y$.
172. **Stable binary CE:** $L=\max(z,0)-zy+\ln(1+e^{-|z|})$.
173. **Backprop delta:** $\delta^l=(W^{l+1})^T\delta^{l+1}\odot f'(z^l)$.
174. **Backprop weight/bias:** $\nabla_{W^l} L=\delta^l(a^{l-1})^T$, $\nabla_{b^l}L=\delta^l$ for one sample.
175. **LayerNorm:** $\mu=d^{-1}\sum_i x_i$, $v=d^{-1}\sum_i(x_i-\mu)^2$, $y=\gamma\odot(x-\mu)/\sqrt{v+\epsilon}+\beta$.
176. **RMSNorm:** $y=\gamma\odot x/\sqrt{d^{-1}\sum_i x_i^2+\epsilon}$.
177. **Residual Jacobian:** $y=x+F(x)$, $J_y=I+J_F$.
178. **Attention projections:** $Q=XW_Q$, $K=XW_K$, $V=XW_V$.
179. **Attention scores/output:** $S=QK^T/\sqrt{d_k}+M$, $A=\operatorname{softmax}_{keys}(S)$, $O=AV$.
180. **Multi-head attention:** $head_i=\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V)$, $O=\operatorname{Concat}(head_1,\ldots,head_h)W_O$.
181. **Transformer blocks:** post-norm $X'=LN(X+Attn(X))$, $X''=LN(X'+FFN(X'))$; pre-norm $X'=X+Attn(LN(X))$, $X''=X'+FFN(LN(X'))$.
182. **FFN:** $FFN(x)=W_2f(W_1x+b_1)+b_2$.
183. **RoPE:** $R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}$ applied per pair; $R_m^TR_n=R_{n-m}$ for linear position angles.
184. **Autoregressive NLL/perplexity:** $L_{NTP}=-\sum_t\ln p_\theta(x_t|x_{<t})$; $PPL=\exp(L_{NTP}/T)$ over T scored tokens.
185. **Entropy/KL:** $H(P)=-\sum_i p_i\ln p_i$, $D_{KL}(P\Vert Q)=\sum_i p_i\ln(p_i/q_i)=H(P,Q)-H(P)$.
186. **Mutual information:** $I(X;Y)=\sum_{x,y}p(x,y)\ln[p(x,y)/(p(x)p(y))]=H(X)-H(X|Y)$ (discrete).
187. **Temperature softmax:** $p_i(T)=e^{z_i/T}/\sum_j e^{z_j/T}$, $T>0$.
188. **InfoNCE:** $L=-\ln\frac{e^{s(q,k^+)/\tau}}{\sum_j e^{s(q,k_j)/\tau}}$ with positive key in denominator, $\tau>0$.
189. **Distillation:** $L=\alpha L_{sup}+(1-\alpha)T^2D_{KL}(p_{teacher,T}\Vert p_{student,T})$.
190. **DPO and KL-regularized RL:** $L_{DPO}=-E\ln\sigma(\beta[\ln\tfrac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\ln\tfrac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}])$; $J_{RL}=E_{x,y\sim\pi_\theta}[r(x,y)]-\beta E_xD_{KL}(\pi_\theta(\cdot|x)\Vert\pi_{ref}(\cdot|x))$.

## 4.7 Numerical computing and engineering (191–201)

191. **Classification metrics:** $Precision=TP/(TP+FP)$, $Recall=TP/(TP+FN)$, $F_1=2PR/(P+R)$, $Accuracy=(TP+TN)/(TP+TN+FP+FN)$; denominators must be defined.
192. **Brier score (binary):** $n^{-1}\sum_i(p_i-y_i)^2$.
193. **Welford online variance:** $\delta=x_n-\mu_{n-1}$, $\mu_n=\mu_{n-1}+\delta/n$, $M_{2,n}=M_{2,n-1}+\delta(x_n-\mu_n)$, $s^2=M_{2,n}/(n-1)$.
194. **Machine epsilon (normal binary precision):** $\epsilon_{mach}=2^{-f}$ for f fraction bits; FP32 $2^{-23}$, FP16 $2^{-10}$, BF16 $2^{-7}$.
195. **Affine quantization/dequantization:** $q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{min},q_{max})$, $\hat x=s(q-z)$, $s>0$.
196. **Uniform rounding error:** $|x-\hat x|\le s/2$ away from saturation with nearest rounding; approximate error variance $s^2/12$ only for suitable uniform-error assumptions.
197. **Online softmax recurrence:** $m'=\max(m,\max S)$, $l'=e^{m-m'}l+\sum_j e^{S_j-m'}$, $u'=e^{m-m'}u+\sum_j e^{S_j-m'}v_j$, $O=u'/l'$.
198. **Dense matmul/attention work:** GEMM ≈ $2mnp$ FLOPs; attention per head ≈ $2t_qt_k(d_k+d_v)$ FLOPs excluding softmax and projections.
199. **KV-cache storage:** $M_{KV}=2BTLh_{kv}d_hb$ bytes for homogeneous dense cache.
200. **Roofline/Amdahl:** $I=FLOPs/bytes$, $P\le\min(P_{peak},BW\times I)$; $Speedup=1/[(1-f)+f/s]$ in ideal Amdahl model.
201. **LoRA:** $W'=W+(\alpha/r)BA$, $\operatorname{rank}(BA)\le r$, trainable adapter parameters $r(d_{in}+d_{out})$.

---

# 5. Whiteboard derivations and end-to-end mathematical understanding

These are the proofs and derivations to practice until you can reproduce them without notes. Each starts from the objective rather than relying on memorized conclusions.

## D01 — Cosine similarity, projections, and distances

Let a and b be nonzero real vectors. The squared distance to a scalar multiple of b is

$$
F(c)=\lVert a-cb\rVert^2=a^Ta-2c b^Ta+c^2b^Tb.
$$

Differentiate: $F'(c)=-2b^Ta+2c b^Tb$. Set it equal to zero. The minimizing coordinate is $c^*=b^Ta/(b^Tb)$. Because $b^Tb>0$, curvature is positive. The residual $a-c^*b$ is orthogonal to b.

For unit vectors, their squared distance is $a^Ta+b^Tb-2a^Tb=2-2\cos\phi$. Thus ranking by cosine similarity and by increasing Euclidean distance is equivalent when all vectors are normalized. Without normalization, this equivalence generally fails.

## D02 — Projection onto an arbitrary subspace and OLS

Let A have independent columns spanning a subspace. To project x, choose c to minimize $\frac12\lVert Ac-x\rVert^2$.

The differential is $dF=(Ac-x)^TA\,dc$, giving $\nabla_cF=A^T(Ac-x)$. Set the gradient to zero:

$$
A^TAc=A^Tx,\quad c=(A^TA)^{-1}A^Tx.
$$

Therefore $\hat x=Ac=Px$ where $P=A(A^TA)^{-1}A^T$. The same proof gives the OLS normal equations $X^TX\beta=X^Ty$.

**What the interviewer wants:** the residual is orthogonal to the columns, not necessarily zero. If $A^TA$ is ill-conditioned, prefer QR or SVD. With orthonormal columns Q, $P=QQ^T$.

## D03 — Spectral theorem intuition and PCA objective

Let $X_c$ be centered data with sample covariance $C=X_c^TX_c/(n-1)$. The projected score vector is $z=X_cw$, with zero mean. Its variance is

$$
\operatorname{Var}_{sample}(z)=\frac{z^Tz}{n-1}
=\frac{w^TX_c^TX_cw}{n-1}=w^TCw.
$$

Require $w^Tw=1$; otherwise arbitrary scaling makes variance unbounded. Use the Lagrangian

$$
\mathcal L(w,\lambda)=w^TCw-\lambda(w^Tw-1).
$$

C is symmetric, so $\nabla_w\mathcal L=2Cw-2\lambda w=0$. Thus $Cw=\lambda w$. Multiplying by $w^T$ gives $w^TCw=\lambda$. Maximal variance is the largest eigenvalue, and subsequent orthonormal eigenvectors capture remaining maximal variance.

**Interview trap:** for a covariance matrix the eigenvectors are axes and the eigenvalues are variances. The score matrix contains projected data, not eigenvectors.

## D04 — PCA via SVD and reconstruction

Substitute thin SVD $X_c=USV^T$ into covariance:

$$
C=\frac{VSU^TUSV^T}{n-1}=\frac{VS^2V^T}{n-1}.
$$

This identifies eigenvectors V and eigenvalues $s_i^2/(n-1)$. For retained basis $W=V_k$, $Z=X_cW$, reconstructed centered data is $X_cWW^T$.

Because orthogonal projection splits energy,

$$
\lVert X_c\rVert_F^2=\lVert X_cWW^T\rVert_F^2+\lVert X_c-X_cWW^T\rVert_F^2.
$$

Maximizing projected variance minimizes reconstruction loss. The omitted squared singular values sum to residual squared Frobenius error. PCA is optimal for this objective, **not necessarily** for prediction accuracy or retrieval recall.

## D05 — Chain rule and backpropagation on a single neuron

Let $z=w^Tx+b$, $a=\sigma(z)$, and $L=\frac12(a-y)^2$.

Compute local derivatives in order:

$$
\frac{dL}{da}=a-y,\quad \frac{da}{dz}=a(1-a),\quad
\nabla_wz=x,\quad \frac{dz}{db}=1.
$$

Then

$$
\nabla_wL=(a-y)a(1-a)x,\quad
\frac{\partial L}{\partial b}=(a-y)a(1-a).
$$

For a deep network replace the single local derivative with a chain of Jacobian products. At branches, sum the gradient contributions. The optimizer then uses the resulting gradient; it is not part of the differentiation itself.

## D06 — Gradient of matrix multiplication

For row-oriented data let $Z=XW$ and upstream $G=\nabla_Z L$. Differentials give $dZ=dXW+XdW$.

$$
dL=\operatorname{tr}(G^TdZ)
=\operatorname{tr}((GW^T)^TdX)+\operatorname{tr}((X^TG)^TdW).
$$

Hence $\nabla_XL=GW^T$ and $\nabla_WL=X^TG$. If $Z=XW+\mathbf1b^T$, then $\nabla_bL=G^T\mathbf1$. Check shapes before implementing. These identities underlie GEMM operations during backpropagation.

## D07 — Softmax Jacobian and cross-entropy gradient

Let $p_i=e^{z_i}/S$ with $S=\sum_k e^{z_k}$. Differentiating the quotient,

$$
\frac{\partial p_i}{\partial z_j}
=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}
=p_i(\delta_{ij}-p_j).
$$

For a normalized target distribution y, $L=-\sum_i y_i\log p_i=-y^Tz+\log\sum_k e^{z_k}$. Therefore,

$$
\nabla_z L=p-y,
\qquad H=\operatorname{diag}(p)-pp^T.
$$

The Hessian is PSD since $v^THv=E_p[v_i^2]-E_p[v_i]^2\ge0$. A common logit shift has zero gradient effect; the Hessian has a null direction along the all-ones vector. This is why logits are not individually identifiable under softmax translation.

## D08 — Why sample variance uses n−1

For IID observations $X_i$ of mean μ and finite variance σ²,

$$
\sum_i(X_i-\bar X)^2
=\sum_i(X_i-\mu)^2-n(\bar X-\mu)^2.
$$

Taking expectations gives $n\sigma^2-n\operatorname{Var}(\bar X)=n\sigma^2-\sigma^2=(n-1)\sigma^2$. Dividing by n−1 gives an unbiased estimator. The identity also explains why the centered observations sum to zero and lose one degree of freedom.

## D09 — Why squared loss yields a conditional mean

For a fixed input x, minimize expected squared error over prediction a. With conditional mean μ and finite second moment,

$$
E[(Y-a)^2|x]=\operatorname{Var}(Y|x)+(\mu-a)^2.
$$

The first term is independent of a; the second is minimized at $a=\mu$. Absolute loss is minimized by a conditional median. This explains why different losses target different conditional statistics and why irreducible variance remains even with the population-optimal predictor.

## D10 — Gaussian maximum likelihood and ridge MAP

Suppose $y_i=f_\theta(x_i)+\epsilon_i$, with independent $N(0,\sigma^2)$ errors and fixed σ. The likelihood is a product of normal densities. Take negative logs:

$$
-\log p(y|X,\theta)=n\log(\sigma\sqrt{2\pi})+\frac{1}{2\sigma^2}\sum_i(y_i-f_\theta(x_i))^2.
$$

Hence minimizing squared residuals equals maximizing likelihood. If weights have prior $w\sim N(0,\tau^2 I)$, negative log posterior includes $\lVert w\rVert^2/(2\tau^2)$. Multiplying by $2\sigma^2$ gives SSE + $(\sigma^2/\tau^2)\lVert w\rVert^2$; ridge corresponds to this Gaussian prior under the stated model. L1 similarly corresponds to an independent Laplace prior in a MAP formulation.

## D11 — Gradient descent stability from eigenvalues

For $L(x)=\frac12x^THx$ where H is symmetric PD, gradient is Hx. Write $H=Q\Lambda Q^T$ and transform to $z=Q^Tx$.

$$
x_{t+1}=(I-\eta H)x_t
\quad\Rightarrow\quad z_{t+1,i}=(1-\eta\lambda_i)z_{t,i}.
$$

Every direction contracts when $|1-\eta\lambda_i|<1$, equivalent to $0<\eta<2/\lambda_{max}$. If $\eta=1/\lambda_{max}$, the smallest-eigenvalue direction contracts by $1-1/\kappa$; large κ can make convergence slow. Real nonconvex objectives need additional analysis; this clean stability condition is for the fixed SPD quadratic.

## D12 — Why attention scores are scaled by √d

Assume q and k are independent vectors, each with independent zero-mean unit-variance components. Let $S=q^Tk=\sum_{i=1}^d q_i k_i$. Each product has expectation zero and variance one. Independent terms give $\operatorname{Var}(S)=d$. Consequently $\operatorname{Var}(S/\sqrt d)=1$.

Large logit scale tends to make softmax sharply concentrated, giving some small gradients. Scaling moderates this effect under these assumptions. Real trained activations may be correlated, so the unit-variance result is a motivation rather than a universal empirical guarantee.

## D13 — Stable blockwise softmax and attention

For independent blocks of logits, define $m=\max_j s_j$, $l=\sum_j e^{s_j-m}$, and $u=\sum_j e^{s_j-m}v_j$. Output is $u/l$.

Appending a block with new maximum $m'$ requires

$$
\sum_{j\in old}e^{s_j-m'}=e^{m-m'}l.
$$

Apply the same scaling to the old numerator. Add the new block's contributions and update m, l, u. By induction these are the exact global sums at the current maximum. Real kernels have floating-point differences. Initialize the first valid block appropriately and explicitly handle all-masked rows. This is the central mathematical mechanism behind memory-efficient tiled attention.

## D14 — KL nonnegativity and cross-entropy

For discrete distributions P and Q with suitable support,

$$
D_{KL}(P\Vert Q)=-\sum_i p_i\log(q_i/p_i).
$$

Because $\log t\le t-1$ for positive t, $-\log(q_i/p_i)\ge1-q_i/p_i$. Summing over support of P gives a lower bound $1-\sum_{i:p_i>0}q_i\ge0$. If Q vanishes where P has positive mass, KL is infinite. Equality requires distributions coincide. Expand the logarithm to obtain $D_{KL}(P\Vert Q)=H(P,Q)-H(P)$, so minimizing cross-entropy for fixed target P minimizes KL.

## D15 — RoPE and relative positions

A 2D rotation is $R(\theta)$, with transpose $R(-\theta)$. Composition satisfies $R(a)R(b)=R(a+b)$. For position m and n, use angles $m\omega$ and $n\omega$:

$$
(R(m\omega)q)^T(R(n\omega)k)
=q^TR(-m\omega)R(n\omega)k
=q^TR((n-m)\omega)k.
$$

Repeat for all coordinate pairs, each using its frequency. This makes the interaction depend on relative position offsets while preserving q and k norms. It does not prove extrapolation to arbitrary unseen context lengths.

---

# 6. Fully worked problems: basic to production level

Try solving each before reading the solution. Interpret every number: what are its units, dimensions and assumptions?

## Linear algebra

### N01. Vector norms and normalization
**Question:** Given $x=(3,-4,12)$, find L1, L2, L∞ and a unit vector.

**Answer:** L1 = 3+4+12 = 19. L2 = $\sqrt{9+16+144}=13$. L∞ = 12. Unit vector = $(3/13,-4/13,12/13)$. Check: its squared norm is 169/169 = 1.

### N02. Dot product, similarity and angle
**Question:** Let a=(1,2), b=(2,1). Find their dot product, cosine similarity and angle.

**Answer:** Dot = 1×2+2×1 = 4. Both norms are √5. Cosine = 4/5 = 0.8. Angle = arccos(0.8) ≈ 36.87°. Euclidean distance = √2. Dot product can exceed one; cosine cannot.

### N03. Multiplication and shapes
**Question:** Multiply A with rows (1,2,3),(4,5,6) by B with rows (1,0),(0,1),(2,3).

**Answer:** A is 2×3, B is 3×2; output is 2×2. Row one: (1+0+6, 0+2+9) = (7,11). Row two: (4+0+12,0+5+18) = (16,23). Result rows (7,11),(16,23).

### N04. Determinant, inverse and solution
**Question:** Solve $Ax=b$ for $A=\begin{bmatrix}2&3\\1&4\end{bmatrix}$, b=(7,6).

**Answer:** Determinant = 8−3 = 5. Inverse = $\frac15\begin{bmatrix}4&-3\\-1&2\end{bmatrix}$. Then x=((28−18)/5, (−7+12)/5)=(2,1). Verification: A(2,1)=(7,6).

### N05. Rank and null space
**Question:** Find rank and null space of a matrix with rows (1,2,3),(2,4,6).

**Answer:** Row two is twice row one, so rank = 1. Solve x+2y+3z=0. Let y=s, z=t; x=−2s−3t. Null space basis = (−2,1,0),(−3,0,1); nullity = 2. Check rank+nullity=3.

### N06. Change of basis
**Question:** Represent (3,1) in basis b₁=(1,1), b₂=(1,−1).

**Answer:** Solve c₁+c₂=3 and c₁−c₂=1. Thus c₁=2, c₂=1. Coordinates (2,1), and recombination gives original vector.

### N07. Gaussian elimination
**Question:** Solve x+y=3, 2x+3y=8.

**Answer:** Subtract twice the first equation from the second: y=2. Then x=1. Both pivot columns are present, so unique solution.

### N08. Matrix transformations and affine maps
**Question:** Transform (2,1) by rotation through +90°, then scale x-coordinate by 2 and y-coordinate by 3. Also compute in reversed order.

**Answer:** Rotation matrix has rows (0,−1),(1,0), so first output (−1,2). Scale gives (−2,6). Reversed order: (4,3) then (−3,4). Different results prove noncommutativity. Useful standard 2D matrices: scaling diag(sₓ,sᵧ); reflection over x-axis diag(1,−1); shear rows (1,k),(0,1). Adding a constant translation is affine, not linear.

### N09. Gram–Schmidt
**Question:** Orthonormalize v₁=(1,1), v₂=(1,0).

**Answer:** $u_1=v_1$ and $q_1=(1,1)/\sqrt2$. Projection of v₂ onto u₁ is (1/2,1/2). Subtract: $u_2=(1/2,-1/2)$, $q_2=(1,-1)/\sqrt2$. Dot of q₁ and q₂=0; each unit length.

### N10. Eigenvalues and eigenvectors
**Question:** Find eigenvalues and normalized eigenvectors of $A=\begin{bmatrix}3&1\\1&3\end{bmatrix}$.

**Answer:** Characteristic equation $(3-\lambda)^2-1=0$, giving λ=4 and λ=2. For λ=4, coordinates equal, giving $(1,1)/\sqrt2$. For λ=2, coordinates opposite, giving $(1,-1)/\sqrt2$. Trace=6 and determinant=8 agree with sum/product.

### N11. SVD truncation and conditioning
**Question:** A diagonal real matrix has diagonal (6,2,0.01). Find condition number, optimal rank-1 Frobenius error and spectral error.

**Answer:** Singular values = 6,2,0.01. κ=6/.01=600. Retain 6; Frobenius error = √(4+.0001)≈2.000025; spectral error = 2. Despite invertibility, the smallest direction is sensitive to perturbation.

### N12. Subspace projection
**Question:** Project x=(4,2,9) onto plane spanned by q₁=(1,0,0) and q₂=(0,1,0).

**Answer:** Q has orthonormal columns, so coordinates Qᵀx=(4,2). Projection QQᵀx=(4,2,0). Residual (0,0,9) is orthogonal to both directions. Squared residual length=81.

## Calculus and optimization

### N13. Chain and product rules
**Question:** Differentiate $f(x)=x^2 e^{3x}$ and evaluate at zero.

**Answer:** Product rule gives $2xe^{3x}+3x^2e^{3x}$. At x=0 the derivative is zero. That is a stationary point, not automatically a global minimum without analysis.

### N14. Partials, gradient and directional derivative
**Question:** For $f(x,y)=x^2+3xy+y^2$, calculate gradient at (2,1) and directional derivative along unit vector (3/5,4/5).

**Answer:** Gradient components $2x+3y=7$ and $3x+2y=8$. Dot with direction is 21/5+32/5 = 53/5 = 10.6. Hessian rows (2,3),(3,2) has eigenvalues 5 and −1. At the origin, its stationary point is a saddle, not a minimum.

### N15. Jacobian calculation
**Question:** $f(x,y)=(x^2+y, xy, e^y)$. Find J at (2,0).

**Answer:** J rows (2x,1),(y,x),(0,eʸ); at (2,0) rows (4,1),(0,2),(0,1). Shape 3×2. For $h=(0.01,-0.02)$, linearized output change is (0.02,−0.04,−0.02).

### N16. Taylor approximation
**Question:** Approximate $e^{0.1}$ using first and second order Maclaurin expansions.

**Answer:** First order: 1+0.1=1.1. Second order: 1+0.1+0.1²/2=1.105. True value ≈1.105171; second-order absolute error ≈0.000171. Small h improves local approximation.

### N17. Gradient descent iterations
**Question:** Minimize $L(w)=(w-4)^2$ from w₀=0 and η=0.1. Find first three iterates.

**Answer:** Gradient = 2(w−4). w₁=.8; w₂=.8−.1(−6.4)=1.44; w₃=1.44−.1(−5.12)=1.952. Error multiplier per step is 0.8. Stable learning rates are between 0 and 1 because curvature is 2.

### N18. Hessian and convexity
**Question:** $f(x,y)=2x^2+xy+y^2$. Is the origin a minimum?

**Answer:** Gradient at origin = (0,0). Hessian rows (4,1),(1,2). Leading principal minor 4 and determinant 7 are positive; Hessian is PD. Hence origin is a strict global minimum for this positive-definite quadratic.

### N19. Constrained optimization
**Question:** Maximize xy given x+y=10.

**Answer:** Lagrangian $xy-\lambda(x+y-10)$. Stationary equations y=λ, x=λ, x+y=10 imply x=y=5. Substituting y=10−x gives $25-(x-5)^2\le25$, proving global maximum 25 on the equality line.

### N20. Simple regression
**Question:** Fit linear regression to (x,y)=(1,3),(2,5),(3,7).

**Answer:** Means x̄=2, ȳ=5. Slope numerator = (−1)(−2)+0+(1)(2)=4. Denominator = 1+0+1=2. Slope 2, intercept 1. Predictions equal observations, so MSE=0 and R²=1.

### N21. One AdamW update
**Question:** θ₀=2, g₁=0.5, β₁=0.9, β₂=0.999, η=0.01, weight decay λ=0.1, ignore ε for arithmetic. Find θ₁.

**Answer:** $m_1=.05$, $v_1=.001(.5)^2=.00025$. Bias-corrected moments .5 and .25. Adaptive decrement=.01×.5/.5=.01; decoupled decay=.01×.1×2=.002. θ₁=2−.01−.002=1.988.

### N22. Nonlinear least squares: one Gauss–Newton update
**Question:** Fit $f(\theta)=\theta^2$ to observation y=4. Starting θ=1, find one Gauss–Newton update.

**Answer:** Residual r=3, prediction Jacobian J=2. Solve $4\Delta=6$ ⇒ Δ=1.5, θnew=2.5. The update is based on local linearization; it overshoots true positive root 2. Damping or line search can improve robustness.

## Statistics, probability and PCA

### N23. Mean, sample/population variance
**Question:** Data (2,4,6).

**Answer:** Mean 4, sum squared deviations 8. Population variance 8/3≈2.6667, population SD≈1.6330. Sample variance 8/(3−1)=4, sample SD=2. Identify which denominator the question requires.

### N24. Covariance and correlation
**Question:** x=(1,2,3), y=(2,4,6). Find sample covariance and Pearson correlation.

**Answer:** Means 2,4. Centered x=(−1,0,1), y=(−2,0,2). Covariance = (2+0+2)/2=2. Sample variances=1 and 4. Correlation=2/(1×2)=1.

### N25. Bayes base-rate reasoning
**Question:** A classifier identifies a rare event with prevalence 1%, sensitivity 99%, and false-positive rate 5%. Given a positive result, what is the probability of the event?

**Answer:** Numerator $0.01\times0.99=0.0099$. Denominator $0.0099+0.99\times0.05=0.0594$. Posterior = 1/6 ≈16.67%. High sensitivity does not guarantee high precision on rare classes.

### N26. Expected value and variance
**Question:** X is 0 with probability 0.7 and 10 with probability 0.3. Compute E[X] and Var(X).

**Answer:** Mean=0+3=3. E[X²]=100×0.3=30. Variance=30−9=21; SD=√21≈4.583.

### N27. Confidence interval
**Question:** A mean latency estimate is 100 ms, n=100 independent samples, s=20 ms. Approximate 95% normal-based confidence interval for mean latency.

**Answer:** SE=20/10=2 ms. Approximate interval =100±1.96×2=[96.08,103.92] ms. This is uncertainty in mean latency, not a statement about where 95% of individual latencies lie. Tail-percentile uncertainty requires a different analysis.

### N28. PCA from raw data
**Question:** Rows of X are (1,2),(3,4),(5,6). Find centered covariance, principal directions and explained variance.

**Answer:** Mean=(3,4). Centered rows (−2,−2),(0,0),(2,2). Matrix $X_c^TX_c$ has every entry 8. Sample covariance has every entry 4. Eigenvalues 8,0; PC1=$(1,1)/\sqrt2$, PC2=$(1,-1)/\sqrt2$. PC1 explains 100% of variance. Scores = (−2√2,0,2√2). Reconstruction with one component is exact.

### N29. PCA proportion and reconstruction error
**Question:** Sample covariance eigenvalues 8,4,2,1; n=101. Retain first two. What variance fraction and total squared reconstruction loss remain?

**Answer:** Total=15, retained=12, EVR=80%. Omitted variance=3. Squared Frobenius reconstruction loss=(101−1)×3=300. Average squared error per row is 300/101≈2.9703, not 3 unless using the n−1 denominator convention.

### N30. Covariance of a linear combination
**Question:** Var(X)=4, Var(Y)=9, Cov(X,Y)=−2. Find Var(2X+Y).

**Answer:** $2^2\cdot4+1^2\cdot9+2\cdot2\cdot1(-2)=16+9-8=17$. Ignoring covariance would incorrectly give 25.

## Deep learning and production mathematics

### N31. Numerically stable softmax
**Question:** Logits=(1000,1001,1002); correct class is the third. Compute probabilities and CE without overflow.

**Answer:** Shift by max=1002: (−2,−1,0). Exponentials≈(.135335,.367879,1), sum≈1.503215. Probabilities≈(.090031,.244728,.665241). CE≈−ln(.665241)=.407606. Gradient p−onehot≈(.090031,.244728,−.334759); its sum is approximately zero.

### N32. Scaled dot-product attention
**Question:** Single query q=(1,0), keys k₁=(1,0), k₂=(0,1), values v₁=(2,0), v₂=(0,4). Compute attention with dₖ=2 and no mask.

**Answer:** Scores (1/√2,0). Softmax first weight ≈.669762, second≈.330238. Output ≈(1.339523,1.320954). With key two masked, weights become (1,0) and output=(2,0).

### N33. Backpropagation through a neuron
**Question:** x=(1,2), w=(0,0), b=0, sigmoid activation and squared loss with y=1. Find weight/bias gradient for half-squared loss.

**Answer:** z=0, a=.5, L=.125. $\delta=(.5-1)\times.5(1-.5)=-.125$. Gradient w=δx=(−.125,−.25), bias=−.125. With η=.1, weights increase by (.0125,.025), bias increases .0125.

### N34. KV-cache capacity
**Question:** L=32 layers, 8 KV heads, head dimension 128, BF16 (2 bytes), 4,096 tokens, one sequence. Compute dense KV bytes.

**Answer:** Bytes per token = 2×32×8×128×2=131,072 =128 KiB. For 4,096 tokens, total=536,870,912 bytes=512 MiB. Eight such sequences require 4 GiB before other allocations. Doubling KV head count doubles this storage.

### N35. Quantization and clipping
**Question:** Symmetric integer quantization scale s=.1, z=0, representable signed range [−127,127]. Quantize values 2.34, −0.26, 20.0.

**Answer:** Round (23.4,−2.6,200) then clip → (23,−3,127). Dequantized=(2.3,−.3,12.7). Absolute errors=(.04,.04,7.3). Clipped values exceed half-step error bound; calibration must handle saturation.

### N36. Roofline and Amdahl
**Question:** Hardware peak 10 TFLOP/s, measured memory bandwidth 100 GB/s, arithmetic intensity 4 FLOP/byte. Ideal roofline limit? Further, 80% of baseline latency is sped up 4×; ideal end-to-end speedup?

**Answer:** Bandwidth bound=100×4=400 GFLOP/s=.4 TFLOP/s. Minimum with peak=0.4 TFLOP/s; memory-bound in the model. Amdahl=1/(.2+.8/4)=2.5×, before transfer and synchronization overhead.

### N37. LoRA parameter count
**Question:** A frozen linear weight is 4096×4096. Rank-16 adapter. How many adapter parameters, excluding biases?

**Answer:** 16(4096+4096)=131,072. Full matrix has 16,777,216 weights. Adapter is 0.78125% of full matrix parameters. This does not mean total training memory or FLOPs fall by exactly that percentage.

### N38. Information-theoretic quantities
**Question:** P=(.5,.5), Q=(.8,.2). Find entropy P, cross-entropy H(P,Q), KL(P||Q) using natural logs.

**Answer:** H(P)=ln2≈.693147. Cross-entropy=−.5ln(.8)−.5ln(.2)=−.5ln(.16)≈.916291. KL=.916291−.693147≈.223144 nats. KL is nonnegative; computing reverse KL generally differs.

### N39. Perplexity
**Question:** A model's token probabilities for three correct tokens are .5, .25, .125. Compute sum NLL, mean NLL, perplexity.

**Answer:** Joint score product =1/64. Sum NLL=ln64≈4.158883. Mean NLL≈1.386294. Perplexity=e^mean=4. It equals inverse geometric mean probability, not inverse arithmetic mean.

### N40. Classification under imbalance
**Question:** TP=20, FP=10, TN=960, FN=10. Compute accuracy, precision, recall and F1.

**Answer:** Total=1,000. Accuracy=(20+960)/1000=.98. Precision=20/30=2/3. Recall=20/30=2/3. F1=2/3. An always-negative classifier would have 970/1000=.97 accuracy yet zero recall. Accuracy alone obscures errors on the minority class.

---

# 7. Senior-level AI engineering scenarios — model answers

The scenarios below are not company-specific interview questions. They exercise the kind of reasoning that transfers from mathematics to production. A strong answer names assumptions, defines a measurement, proposes a controlled experiment, and discusses trade-offs.

## S01 — RAG similarity metric changes the retrieval rankings

**Interviewer:** Switching a RAG retriever from cosine similarity to inner product changed its top-k documents. Why? Can you make them equivalent?

**Model answer:** Dot product equals the product of query norm, document norm and directional cosine. A high-norm document may rank above a lower-norm document with better directional alignment. If all documents are unit normalized and the query is nonzero, dot-product rankings equal cosine rankings (a constant query norm multiplies all scores); with both unit normalized, squared Euclidean distance equals 2−2cosine. Handle zero vectors. Verify whether the embedding model was trained for dot product or cosine; normalization can discard a useful norm signal. Compare recall@k, nDCG, end-to-end answer quality, latency and index memory on a representative held-out evaluation set.

## S02 — PCA retains 99% variance but retrieval quality drops

**Interviewer:** Explain why a 99% explained-variance embedding compressor can still cause a large accuracy regression.

**Model answer:** PCA optimizes reconstruction/variance, not the supervised semantic objective. Low-variance directions may distinguish similar documents, rare classes or fine-grained entities. Centering changes the geometry relative to dot product and cosine, and projecting removes directions. Compare rankings before and after compression, measure recall@k and MRR per category, fit the transform on training data only, and evaluate several ranks. Normalize again if the target metric requires it. Choose a quality–memory–latency operating point instead of assuming the largest explained-variance ratio is sufficient.

## S03 — Normal equations appear correct but inference is unstable

**Interviewer:** Linear regression has a nonsingular design Gram matrix, yet small input changes cause huge coefficient differences. Why?

**Model answer:** Invertibility does not imply numerical stability. The smallest singular value of X can be tiny, making the solution highly sensitive. Forming $X^TX$ squares the 2-norm condition number for full-column-rank X. Inspect singular values, scaling, residuals and coefficient variance. Use QR/SVD least squares instead of explicit inverse, consider ridge regularization and evaluate prediction stability. If coefficients themselves need interpretation, quantify uncertainty and diagnose multicollinearity.

## S04 — LLM loss becomes NaN after enabling lower precision

**Interviewer:** The FP32 run is stable but an FP16 run fails after several hundred updates. Investigate.

**Model answer:** Check first occurrence of nonfinite inputs, outputs, weights and gradients layer by layer. FP16's limited exponent range can overflow activations or gradients, and small gradients may underflow. Distinguish overflow, division by near-zero, all-masked attention, unstable exponentials and stale optimizer states. Use stable cross-entropy from logits, max-subtracted softmax and suitable accumulation precision. Evaluate dynamic loss scaling for FP16, unscale before clipping, and consider BF16 if supported. Reproduce with fixed input batches and compare to a higher-precision reference; do not merely lower learning rate until symptoms disappear.

## S05 — A fused attention kernel differs slightly from the reference

**Interviewer:** A tiled attention kernel is mathematically equivalent, but outputs are not bit-identical. Is it wrong?

**Model answer:** Floating-point operations are non-associative. Tile order, reduction tree, fused multiply-add, accumulation precision and exponential approximation can introduce small changes. Check shapes, mask semantics, scale, padding, head grouping and all-masked behavior first. Compare against a reliable FP32/FP64 reference with justified absolute and relative tolerances, report maximum and distribution of errors, then run task-level regression and long-context stress tests. Require exact equality only where the format/operation guarantees it. Never hide large discrepancies behind loose tolerances.

## S06 — GQA and long-context memory

**Interviewer:** A 32-layer decoder is memory constrained. Is reducing KV heads useful?

**Model answer:** Under a homogeneous dense cache, bytes scale as $2BTLh_{kv}d_hb$. Halving KV heads halves the theoretical KV storage, independent of query-head count. However, converting a trained MHA model to grouped-query attention is an architectural change and may require training or a compatible checkpoint; it is not automatically a drop-in. Compare memory allocation, generation latency, throughput and quality with actual kernels. Paged allocation helps fragmentation and scheduling, not necessarily the logical bytes per stored token.

## S07 — A 7B model's CPU/NPU decode is slower than expected

**Interviewer:** A device has high advertised TOPS. Why is actual decoding slow?

**Model answer:** TOPS is peak under particular operation/precision assumptions, not measured tokens/s. At low batch sizes, generation may require repeated model-weight reads and have low arithmetic intensity. Bound throughput with memory bytes and compute intensity, then profile CPU preprocessing, NPU dispatch, unsupported operators, format conversions, transfers, cache, synchronization and autoregressive sequential dependency. Measure prefill and decode separately, vary batch/context, track time to first token, inter-token latency and tokens/s. Consider supported quantized weights, operator fusion and scheduling; verify quality, and report bottlenecks instead of assuming peak compute is attainable.

## S08 — Quantized weights have small MSE but accuracy collapses

**Interviewer:** Why doesn't low weight reconstruction MSE guarantee inference quality?

**Model answer:** A parameter perturbation's effect depends on input activation distributions and sensitivity of downstream operations. Rare but important activation directions can amplify error, and layer errors compound. Analyze activation outliers, scales, clipping rates, output error, residual paths and layer sensitivity. Compare per-channel/group scales and mixed-precision exceptions. Use representative calibration data and held-out downstream evaluations. Separate weight-only from activation quantization; unsupported kernels may erase speed benefits.

## S09 — Increasing batch size changes training dynamics

**Interviewer:** Why does a larger batch not guarantee faster convergence or better quality?

**Model answer:** It reduces gradient-estimation noise under suitable sampling, but changes updates per epoch, learning-rate tuning requirements, communication, memory and utilization. Compare equal-token budgets, not just epochs. Check gradient accumulation semantics: sum or average consistently across microbatches and workers. Measure validation loss, task quality, throughput and optimizer stability. Gradient noise may affect generalization; the optimal batch is problem and hardware dependent.

## S10 — AdamW and L2 penalty produce different results

**Interviewer:** Both penalize weights, so why do their trajectories differ?

**Model answer:** With L2 penalty, a term proportional to weights is added to the gradient and undergoes Adam's moment and adaptive scaling operations. AdamW separately multiplies weights by a shrink factor while adapting the task gradient. The resulting parameter trajectories differ in general. For comparisons, align learning-rate schedules, decay coefficient conventions, excluded parameters and number of updates.

## S11 — DPO loss decreases but real preference evaluation worsens

**Interviewer:** Your preference objective improves on train data yet humans prefer an earlier checkpoint. Diagnose.

**Model answer:** DPO optimizes relative chosen/rejected log-probability differences under a reference policy on supplied pairs; training loss is not the same as broad human preference. Check pair quality, length-related artifacts, duplicates, log-probability masks, tokenizer consistency, reference policy, β, and distribution shift. Monitor chosen and rejected likelihoods independently, KL/time drift, held-out preference accuracy, instruction following and generation quality. Use controlled human or well-calibrated evaluation with paired comparisons. Lower DPO loss alone is insufficient for a release decision.

## S12 — Perplexity improves while reasoning quality falls

**Interviewer:** Why can this happen?

**Model answer:** Perplexity is the exponential of average token NLL on a particular corpus. It may improve via predicting common syntax and lexical patterns, while reasoning tasks depend on sequences of correct intermediate decisions, task coverage and decoding behavior. Ensure comparable tokenization and masking, then measure reasoning correctness, robustness and downstream metrics with representative test sets. Analyze per-category error and avoid test leakage.

## S13 — Two models differ by 0.7 percentage points on a benchmark

**Interviewer:** Can you declare the better model?

**Model answer:** Not without the sample size, test design, variance and cost of deployment. Use paired outcome differences on identical examples when possible, with bootstrap or appropriate test and confidence intervals. Check subgroup regressions, selection on the test set, multiple comparisons and stochastic generation seeds. Decide if the effect is practically significant relative to latency, memory and reliability. If uncertainty overlaps meaningful harm, collect additional evidence rather than claiming superiority.

## S14 — Incorrect causal mask produces suspiciously excellent validation loss

**Interviewer:** What mathematical and implementation checks do you perform?

**Model answer:** The autoregressive factorization assumes $p(x_t|x_{<t})$, so future positions cannot affect earlier logits. Test prefix invariance: change suffix tokens and confirm earlier valid logits do not change within tolerance. Verify target shifting and loss masks, padding, packed sequence boundaries, KV positions and each backend's mask conventions. Compare train/eval data and a reference attention implementation. A sharply better loss could be future-token leakage, not model learning.

## S15 — Quantized dot product can overflow before dequantization

**Interviewer:** How would you reason about the accumulator range?

**Model answer:** For symmetric signed integer operands with magnitudes at most a and b, summing n products has worst-case magnitude n×a×b. Signed int32's positive limit is $2^{31}-1$. With both magnitudes ≤127 and n=4096, bound is 66,064,384, within int32. But zero-points can enlarge centered ranges, and fused reductions, bias additions or intermediate accumulators change the bound. Check exact hardware semantics and test extremes. Use wider or chunked accumulation where required.

---

# 8. Implementation laboratories and verification

The following eight small NumPy laboratories deliberately avoid large frameworks so you can understand the mathematical operation directly. They are educational reference implementations, not optimized production kernels. Copy the Python block into a file and execute with Python 3 and NumPy.

## Reference lab suite: eight independent assertions

```python
import numpy as np

def lab_projection():
    A = np.array([[1., 1.], [1., 0.], [0., 1.]])
    x = np.array([3., 1., 2.])
    Q, R = np.linalg.qr(A, mode="reduced")
    p = Q @ (Q.T @ x)
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(A.T @ (x - p), 0)
    assert np.allclose(p, A @ np.linalg.lstsq(A, x, rcond=None)[0])

def lab_pca():
    X = np.array([[1., 2.], [3., 4.], [5., 6.]])
    mu = X.mean(axis=0)
    C = X - mu
    U, s, Vt = np.linalg.svd(C, full_matrices=False)
    W = Vt[:1].T
    Z = C @ W
    Xhat = Z @ W.T + mu
    ev = s**2 / (len(X) - 1)
    assert np.allclose(ev, [8., 0.])
    assert np.allclose(Xhat, X)

def lab_gradient_check():
    A = np.array([[1., 2.], [3., 4.], [2., -1.]])
    b = np.array([1., 0., 2.])
    x = np.array([0.3, -0.7])
    v = np.array([0.6, 0.8])
    F = lambda x: 0.5 * np.sum((A @ x - b)**2)
    g = A.T @ (A @ x - b)
    h = 1e-5
    fd = (F(x + h*v) - F(x - h*v)) / (2*h)
    assert np.allclose(fd, g @ v, rtol=1e-7, atol=1e-8)

def lab_softmax_ce():
    z = np.array([1000., 1001., 1002.])
    def loss(z):
        m = z.max()
        return m + np.log(np.exp(z-m).sum()) - z[2]
    p = np.exp(z-z.max())
    p /= p.sum()
    g = p - np.array([0., 0., 1.])
    h = 1e-4
    basis = np.eye(3)
    fd = np.array([(loss(z+h*v)-loss(z-h*v))/(2*h)
                   for v in basis])
    assert np.allclose(g, fd, atol=1e-7)
    assert np.isclose(loss(z), 0.4076059644)
    assert np.isclose(p.sum(), 1.)

def lab_online_attention():
    s = np.array([1000., 998., 1001., 997.])
    V = np.array([[1., 2.], [3., 1.], [2., 0.], [4., 3.]])
    p = np.exp(s-s.max())
    reference = (p @ V) / p.sum()
    m = -np.inf
    l = 0.
    u = np.zeros(V.shape[1])
    for i in range(0, len(s), 2):
        block = s[i:i+2]
        new_m = max(m, block.max())
        alpha = np.exp(m-new_m)
        weights = np.exp(block-new_m)
        l = alpha*l + weights.sum()
        u = alpha*u + weights @ V[i:i+2]
        m = new_m
    assert np.allclose(reference, u/l)

def lab_quantization():
    x = np.array([2.34, -0.26, 20.0])
    scale = 0.1
    q = np.clip(np.rint(x/scale), -127, 127).astype(np.int8)
    y = scale*q.astype(np.float64)
    assert np.array_equal(q, [23, -3, 127])
    assert np.allclose(y, [2.3, -0.3, 12.7])
    assert np.max(np.abs(x[:2]-y[:2])) <= scale/2

def lab_gd():
    H = np.diag([1., 10.])
    x = np.array([2., 2.])
    eta = 0.1
    errors = []
    for _ in range(100):
        errors.append(0.5*x @ H @ x)
        x = x - eta*(H @ x)
    assert np.all(np.diff(errors) <= 1e-12)
    assert np.linalg.norm(x) < 1e-3

def lab_welford():
    x = np.array([1e8+1, 1e8+2, 1e8+3, 1e8+4])
    mean, m2 = 0., 0.
    for n, value in enumerate(x, 1):
        delta = value - mean
        mean += delta/n
        m2 += delta*(value-mean)
    assert np.isclose(mean, x.mean())
    assert np.isclose(m2/(len(x)-1), x.var(ddof=1))

LABS = [
    lab_projection, lab_pca, lab_gradient_check, lab_softmax_ce,
    lab_online_attention, lab_quantization, lab_gd, lab_welford,
]
for fn in LABS:
    fn()
    print(fn.__name__, "PASS")
```

### Take these further

| Lab | Advanced extension | What to verify |
|---|---|---|
| Projection | Add nearly dependent columns; compare normal equations and QR/SVD | Residual norm, condition number, coefficient sensitivity |
| PCA | Compress a synthetic dataset containing a low-variance label signal | Explained variance vs held-out classification accuracy |
| Gradient | Sweep finite-difference step sizes from 1e−1 to 1e−12 | Truncation vs rounding error; compare double and single precision |
| Softmax | Implement causal/padding masks, including all-masked rows | No future leakage, row sums, finite outputs for valid rows |
| Attention | Tile over multiple key blocks and compare different reduction orders | Output norms, max error, latency and peak memory |
| Quantization | Compare per-tensor and per-channel scale on data with outliers | Saturation fraction, reconstruction error and output prediction error |
| Gradient descent | Sweep step sizes near the analytic stability threshold | Oscillation/divergence and convergence in each eigen-direction |
| Variance | Process batches then merge moments in different orders | Numerical stability and streaming consistency |
| CPU/NPU | Run identical model/input workload on available devices | TTFT, inter-token latency, throughput, CPU/NPU transfers, memory and quality |

Do not report extension results as completed until you actually execute them using appropriate hardware and datasets. The suite above checks small mathematical identities, not industrial-scale performance.

---

# 9. Revision checklist — progressively test yourself

## The 25 traps to rehearse in 10 minutes

| Trap | Correct answer |
|---|---|
| Continuous implies differentiable? | No; absolute value at zero. |
| Zero gradient means minimum? | No; may be saddle or maximum. |
| Zero covariance means independent? | Generally no; jointly Gaussian exception. |
| High variance means predictively important? | No. |
| Cosine similarity is a metric? | Not generally; commonly used cosine dissimilarity is not a metric. |
| Matrix multiplication commutes? | Not generally. |
| Every square matrix has an inverse? | No; must be full rank. |
| Every matrix is diagonalizable? | No; complete eigenbasis required. |
| All real matrices have real eigenvalues? | No; real symmetric matrices guarantee real eigenvalues. |
| PCA requires labels? | No. |
| PCA always improves accuracy? | No. |
| PCA always preserves all information? | No; discarded directions may contain signal. |
| Standardizing creates a normal distribution? | No. |
| Larger learning rate always speeds training? | No; can diverge. |
| Backprop and gradient descent are synonyms? | No; gradient calculation vs parameter update. |
| Adam always beats SGD? | No; objective and tuning matter. |
| MSE robust to outliers? | No; quadratic penalty. |
| High R² proves causality? | No. |
| P-value is P(null true)? | No. |
| KL is symmetric? | No. |
| Entropy always measured in bits? | No; log₂ gives bits, ln gives nats. |
| Softmax preserves logits uniquely? | No; common translations yield the same probabilities. |
| Attention equals cosine similarity? | No; normally scaled dot products and softmax. |
| More embedding dimensions always help? | No. |
| Mixed precision exactly reproduces FP32? | Not generally. |

## Recall, derive, implement and diagnose

Mark each item only if you can complete it without reading, and demonstrate it with a fresh example.

### Level 1 — Fundamentals

- [ ] Compute norms, angles, projections, determinants, inverses, rank and matrix products by hand.
- [ ] Solve a linear system with elimination and distinguish all solution cases.
- [ ] Explain span, basis, independence, rank-nullity and affine vs linear maps.
- [ ] Differentiate scalar and multivariable expressions with product and chain rules.
- [ ] Compute gradient, Jacobian, Hessian and Taylor approximations.
- [ ] Compute mean, both variance conventions, covariance, correlation and Bayes posterior.
- [ ] Solve regression and PCA on small matrices.
- [ ] Explain common probability distributions and their assumptions.

### Level 2 — Mathematical interview strength

- [ ] Derive the 15 whiteboard results from assumptions without memorizing the final step only.
- [ ] Solve all 40 worked problems independently and vary the given values.
- [ ] Derive softmax-CE gradient and matrix multiplication gradient.
- [ ] Explain difference between Hessian, Jacobian, JVP and VJP; explain why Hessians are impractical at LLM scale.
- [ ] Explain convexity, smoothness, learning-rate bounds, Newton, KKT and regularization.
- [ ] Explain OLS conditioning, pseudoinverse, SVD, PSD and low-rank approximation.
- [ ] Explain Bessel correction, MLE/MAP, LLN/CLT, confidence intervals and hypothesis tests.

### Level 3 — Senior AI engineering readiness

- [ ] Implement the eight labs and their deeper extensions.
- [ ] Derive attention scaling, causal constraints, RoPE relative positions and online softmax.
- [ ] Estimate KV memory, FLOPs and arithmetic intensity from a real architecture.
- [ ] Debug NaNs and quantify FP16/BF16/int8 precision trade-offs.
- [ ] Explain SFT, RLHF, DPO, knowledge distillation and contrastive training objectives.
- [ ] Design a paired model evaluation with leakage prevention and uncertainty.
- [ ] Diagnose CPU/NPU bottlenecks by separating compute, transfers and memory.
- [ ] Explain when assumptions fail and propose measurable mitigations.

## Suggested 30-day practice schedule

| Days | Focus | Exit exercise |
|---|---|---|
| 1–4 | Vectors, matrix operations, spaces and projections | Solve N01–N09 without help |
| 5–7 | Eigenvalues, SVD, conditioning and PCA | Derive D01–D04, implement PCA |
| 8–11 | Differential and matrix calculus | Derive backprop and matrix gradients |
| 12–15 | Optimization, regression, convexity | Solve stability/regression problems, vary LR |
| 16–19 | Probability and statistics | Bayes, MLE/MAP, intervals and paired evaluation |
| 20–23 | Neural networks and LLM objectives | Derive softmax, attention, KL and RoPE |
| 24–27 | Numerical stability and hardware inference | Quantization, KV budget, attention reference |
| 28–30 | Mock interview and production case studies | Answer 15 scenarios with calculations and evidence |

A high score on this handbook is not proof of production experience. Senior engineers also need architecture understanding, strong coding and debugging, distributed systems, operating systems, data pipelines, deployment, reliability, security, communication and evidence from real projects. Use this material as the mathematics foundation, then build and measure systems rather than merely remembering terminology.

---

# End of handbook

