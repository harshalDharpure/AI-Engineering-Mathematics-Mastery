# 200 Solved Numerical Problems for AI Engineering

## Mathematics practice companion — basic to advanced

**The Inference AI · Interview and production engineering edition**

This standalone practice workbook accompanies [AI Engineering Mathematics Master Handbook](AI_Engineering_Mathematics_Master_Handbook.md). It contains exactly 200 distinct numerical exercises organized by topic, with source formula-entry references, worked substitutions, calculation steps, final answers, and practical interview traps. The cross-index at the end links every one of the 201 numbered formula entries to a relevant exercise. Some formula entries combine several identities; the mapping covers the numbered entries, not every possible variant or proof.

**Study method:** hide the solution mentally or fold the problem heading in your Markdown editor. First write shapes, units, assumptions, formula and substitutions on paper. Then check the answer and explain the practical interpretation. Recompute with different inputs to avoid memorizing a solution. Aim to complete 10–15 per day; return to errors using spaced repetition.

**Conventions:** ln denotes natural logarithm; exp uses base e; mean losses use the stated denominator; probability examples use synthetic inputs. Matrix notation [[a,b],[c,d]] gives rows. Vector products use columns except row-batched layers. Numerical answers are rounded display values, not exact symbolic equality unless stated. GB denotes decimal 10⁹ bytes; GiB denotes 2³⁰ bytes. FLOP counts treat multiply and add as two operations. System capacities and throughput bounds are simplified models, not measured device benchmarks.

## Curriculum

| Problems | Section | Count |
|---|---|---:|
| [001–040](#p001) | Vectors, matrices, linear algebra and decompositions | 40 |
| [041–071](#p041) | Single-variable and multivariate calculus | 31 |
| [072–100](#p072) | Optimization, regression and numerical conditioning | 29 |
| [101–136](#p101) | Probability, statistics and model evaluation | 36 |
| [137–150](#p137) | PCA, SVD and dimensionality reduction | 14 |
| [151–180](#p151) | Neural networks, Transformers and information theory | 30 |
| [181–200](#p181) | Post-training, precision and production AI systems | 20 |



### Problem-solving progression

1. Foundation: write every intermediate operation. 2. Intermediate: compute unfamiliar numerical inputs without looking at the formula. 3. Advanced: defend assumptions, identify failure modes, and translate the calculation into a measurement or unit test.


---


# Part 1 — Vectors, matrices, linear algebra and decompositions

Foundation → interview-level algebra.

<a id="p001"></a>

### Problem 001 — Embedding vector norms

**Handbook formula entries:** 1–5.

**Question:** An embedding has coordinates (−6, 2, 3). Compute its L1, L2, squared L2, infinity and L3 norms.

**Formula / method:** L1=Σ∣xᵢ∣, L2=√Σxᵢ², L∞=max∣xᵢ∣, Lp=(Σ∣xᵢ∣ᵖ)^(1/p).


**Detailed solution:**

1. Take absolute values (6,2,3): their sum is 11.

2. Square coordinates: (36,4,9), sum 49; take square root 7.

3. Largest absolute coordinate is 6; cubic sum is 216+8+27=251.


**Final answer:** L1=11; L2=7; squared L2=49; L∞=6; L3=6.3079935.

**Interview / production takeaway:** Squared L2 is not an actual norm; Lp needs p≥1.


---

<a id="p002"></a>

### Problem 002 — RAG dot product versus cosine

**Handbook formula entries:** 6,7.

**Question:** Query q=(2,1), documents A=(4,0), B=(2,2). Compute dot products and cosine similarity, rank documents by each.

**Formula / method:** q·d=Σqᵢdᵢ; cosine=q·d/(‖q‖‖d‖).


**Detailed solution:**

1. Dot scores are 8 and 6.

2. Query norm √5; documents have norms 4 and √8.

3. Divide each dot by its corresponding norm product.


**Final answer:** Dot ranks A>B; cosine A=0.8944272, B=0.9486833, so B>A.

**Interview / production takeaway:** Unnormalized dot product can reward large document norms rather than direction.


---

<a id="p003"></a>

### Problem 003 — Distance between sensor vectors

**Handbook formula entries:** 8–10.

**Question:** For x=(1,−2,4), y=(4,2,4), calculate Euclidean, Manhattan and Minkowski p=3 distances.

**Formula / method:** dₚ=(Σ∣xᵢ−yᵢ∣ᵖ)^(1/p).


**Detailed solution:**

1. Differences x−y=(−3,−4,0); absolute differences (3,4,0).

2. Square sum 9+16=25; absolute sum 7.

3. Cube sum 27+64=91; take cube root.


**Final answer:** L2=5, L1=7, L3=4.4979414.

**Interview / production takeaway:** Distance choice changes nearest-neighbor ranking; feature units matter.


---

<a id="p004"></a>

### Problem 004 — Unit-vector retrieval equivalence

**Handbook formula entries:** 11,15.

**Question:** Normalize x=(6,8), y=(0,5). Verify squared Euclidean distance equals 2(1−cosine).

**Formula / method:** x̂=x/‖x‖; unit distance²=2(1−x̂·ŷ).


**Detailed solution:**

1. Norms 10 and 5 give x̂=(0.6,0.8), ŷ=(0,1).

2. Cosine =0.8; squared coordinate differences .36+.04=.4.

3. Check 2(1−.8)=.4.


**Final answer:** Normalized vectors (0.6,0.8),(0,1); distance=0.6324555.

**Interview / production takeaway:** The identity requires both vectors to have unit norm; a zero vector needs special handling.


---

<a id="p005"></a>

### Problem 005 — Orthogonality and norm inequalities

**Handbook formula entries:** 12–14.

**Question:** For u=(2,−3), v=(3,2), test orthogonality and Cauchy–Schwarz and triangle inequalities.

**Formula / method:** u·v=0 for orthogonality; ∣u·v∣≤‖u‖‖v‖; ‖u+v‖≤‖u‖+‖v‖.


**Detailed solution:**

1. Dot=6−6=0, each norm √13.

2. Magnitude product is 13, so 0≤13.

3. u+v=(5,−1), norm √26; upper bound 2√13.


**Final answer:** Orthogonal; triangle comparison 5.0990195≤7.2111026.

**Interview / production takeaway:** Orthogonality is a geometric statement, not statistical independence.


---

<a id="p006"></a>

### Problem 006 — Linear combination and independence

**Handbook formula entries:** 16,17.

**Question:** v₁=(1,2), v₂=(3,1). Express x=(7,4) in this basis and test dependence.

**Formula / method:** Vc=x; independent iff Vc=0 has only zero solution.


**Detailed solution:**

1. Equations c₁+3c₂=7, 2c₁+c₂=4.

2. Subtract second from twice first: 5c₂=10, c₂=2; c₁=1.

3. For zero RHS same elimination forces c₂=0 and c₁=0.


**Final answer:** Coordinates (1,2); independent.

**Interview / production takeaway:** Columns, not rows, are the basis vectors in this convention.


---

<a id="p007"></a>

### Problem 007 — Rank-nullity and redundant features

**Handbook formula entries:** 18.

**Question:** A has rows (1,2,0,1), (2,4,0,2), (0,0,1,1). Find rank and a null-space basis.

**Formula / method:** rank+nullity=number of columns; solve Ax=0.


**Detailed solution:**

1. Second row is twice first; first and third independent, rank 2.

2. From x₁+2x₂+x₄=0, x₃+x₄=0, set x₂=s,x₄=t.

3. x=(-2s−t,s,−t,t), so two free directions.


**Final answer:** rank 2, nullity 2; basis (−2,1,0,0),(−1,0,−1,1).

**Interview / production takeaway:** Redundant features can make coefficients nonidentifiable even if predictions fit.


---

<a id="p008"></a>

### Problem 008 — Coordinates in a nonstandard basis

**Handbook formula entries:** 19.

**Question:** Let basis B have columns (2,0),(1,1). Convert x=(9,3) to B coordinates then reconstruct.

**Formula / method:** c=B⁻¹x; x=Bc.


**Detailed solution:**

1. Solve 2c₁+c₂=9, c₂=3.

2. c₁=(9−3)/2=3.

3. Reconstruct 3(2,0)+3(1,1)=(9,3).


**Final answer:** c=(3,3).

**Interview / production takeaway:** Coordinates change, the physical vector does not.


---

<a id="p009"></a>

### Problem 009 — Operator change of basis

**Handbook formula entries:** 20.

**Question:** A=diag(3,1), B columns (1,1),(1,−1). Calculate A in B coordinates.

**Formula / method:** A_B=B⁻¹AB.


**Detailed solution:**

1. B⁻¹=0.5B because B²=2I.

2. AB has rows (3,3),(1,−1).

3. Multiply 0.5B by AB; diagonal entries 2, off-diagonal 1.


**Final answer:** A_B=((2, 1), (1, 2)).

**Interview / production takeaway:** Changing basis is a similarity transformation; eigenvalues remain 3 and 1.


---

<a id="p010"></a>

### Problem 010 — Dense layer contraction

**Handbook formula entries:** 21.

**Question:** X has rows (1,2,0),(−1,1,3); W has rows (2,0),(1,3),(4,−2). Calculate XW and its shape.

**Formula / method:** Cᵢⱼ=Σₖ XᵢₖWₖⱼ.


**Detailed solution:**

1. Inputs shape 2×3, weights 3×2, so output 2×2.

2. First row: (2+2+0,0+6+0)=(4,6).

3. Second row: (−2+1+12,0+3−6)=(11,−3).


**Final answer:** ((4, 6), (11, -3)).

**Interview / production takeaway:** The contraction axis is the feature dimension, not batch.


---

<a id="p011"></a>

### Problem 011 — Transpose order trap

**Handbook formula entries:** 22.

**Question:** A=[[1,2],[0,1]], B=[[2,0],[3,1]]. Compute (AB)ᵀ and BᵀAᵀ.

**Formula / method:** (AB)ᵀ=BᵀAᵀ.


**Detailed solution:**

1. AB has rows (8,2),(3,1).

2. Transpose to rows (8,3),(2,1).

3. Bᵀ has rows (2,3),(0,1), Aᵀ rows (1,0),(2,1); multiply to get identical result.


**Final answer:** ((8, 3), (2, 1)).

**Interview / production takeaway:** Transposing both factors without reversing order is generally wrong.


---

<a id="p012"></a>

### Problem 012 — Inverse of a composite transformation

**Handbook formula entries:** 23–26.

**Question:** A=[[2,1],[0,1]], B=diag(1,3). Find det(AB), (AB)⁻¹, det((AB)⁻¹).

**Formula / method:** det(AB)=det(A)det(B); (AB)⁻¹=B⁻¹A⁻¹.


**Detailed solution:**

1. det A=2, det B=3; AB=[[2,3],[0,3]], det 6.

2. A⁻¹=[[.5,−.5],[0,1]], B⁻¹=diag(1,1/3).

3. B⁻¹A⁻¹=[[.5,−.5],[0,1/3]]; product with AB gives I.


**Final answer:** det=6; inverse=((0.5, -0.5), (0, 0.3333333)); inverse det=1/6; transpose determinant remains 6.

**Interview / production takeaway:** Do not apply A⁻¹B⁻¹ in original order.


---

<a id="p013"></a>

### Problem 013 — Adjugate inverse in three dimensions

**Handbook formula entries:** 27.

**Question:** Invert A=[[2,1,0],[0,3,0],[0,0,4]] using cofactors.

**Formula / method:** A⁻¹=adj(A)/det A.


**Detailed solution:**

1. Triangular determinant=2×3×4=24.

2. Compute cofactor matrix rows (12,0,0),(−4,8,0),(0,0,6).

3. Transpose cofactors to adjugate and divide entries by 24.


**Final answer:** ((0.5, -0.1666667, 0), (0, 0.3333333, 0), (0, 0, 0.25)).

**Interview / production takeaway:** For large matrices, use a solve or factorization instead of explicit cofactors.


---

<a id="p014"></a>

### Problem 014 — Affine neural predictor

**Handbook formula entries:** 28.

**Question:** For A=[[2,−1],[1,1]], b=(3,−2), x=(4,2), compute Ax and Ax+b. Is F(x)=Ax+b linear?

**Formula / method:** T=Ax; F=Ax+b; linear maps must send 0 to 0.


**Detailed solution:**

1. Multiply rows: (8−2,4+2)=(6,6).

2. Add b: (9,4).

3. Evaluate F(0)=b≠0, so affine but not linear.


**Final answer:** T(x)=(6,6); F(x)=(9,4).

**Interview / production takeaway:** Deep learning libraries commonly call affine layers linear layers.


---

<a id="p015"></a>

### Problem 015 — Orthogonal rotation

**Handbook formula entries:** 29.

**Question:** Q=[[0,−1],[1,0]], x=(5,12). Compute Qx, QᵀQ and norms.

**Formula / method:** QᵀQ=I implies Q⁻¹=Qᵀ and norm preservation.


**Detailed solution:**

1. Matrix product gives Qx=(−12,5).

2. QᵀQ has diagonal 1 and off-diagonal 0.

3. Original and output squared norms 25+144=169.


**Final answer:** Qx=(−12,5), both norms 13, det Q=1.

**Interview / production takeaway:** Rotations preserve Euclidean lengths but change coordinates.


---

<a id="p016"></a>

### Problem 016 — Projection onto an embedding direction

**Handbook formula entries:** 30.

**Question:** Project a=(5,1,2) onto b=(1,2,2), calculate residual and confirm orthogonality.

**Formula / method:** c=bᵀa/(bᵀb); p=cb; r=a−p.


**Detailed solution:**

1. Dot=5+2+4=11, norm squared=1+4+4=9.

2. c=11/9, p=(11/9,22/9,22/9).

3. r=(34/9,−13/9,−4/9); b·r=(34−26−8)/9=0.


**Final answer:** p=(1.2222222, 2.4444444, 2.4444444), residual norm=4.0688519.

**Interview / production takeaway:** Projection onto a nonunit direction requires denominator bᵀb.


---

<a id="p017"></a>

### Problem 017 — Projection onto a nonorthogonal subspace

**Handbook formula entries:** 31.

**Question:** A columns (1,1,0),(1,0,1), x=(2,3,4). Compute projection using normal equations.

**Formula / method:** c=(AᵀA)⁻¹Aᵀx; p=Ac.


**Detailed solution:**

1. Gram rows (2,1),(1,2); RHS=(5,6).

2. Solve 2c₁+c₂=5 and c₁+2c₂=6 ⇒ c₁=4/3,c₂=7/3.

3. p=(11/3,4/3,7/3); residual=(−5/3,5/3,5/3) has zero dot with each column.


**Final answer:** p=(11/3,4/3,7/3).

**Interview / production takeaway:** Independence of columns is required for the inverse formula; use QR or SVD when ill-conditioned.


---

<a id="p018"></a>

### Problem 018 — Orthonormal projection matrix

**Handbook formula entries:** 32.

**Question:** Let Q have columns (1,0,0),(0,1/√2,1/√2). Construct P and project (2,4,0).

**Formula / method:** P=QQᵀ; P²=P; residual orthogonal.


**Detailed solution:**

1. Qᵀx=(2,4/√2).

2. Multiply by Q: p=(2,2,2).

3. P=[[1,0,0],[0,.5,.5],[0,.5,.5]]; squaring P reproduces P and Qᵀr=0.


**Final answer:** Projection (2,2,2), residual (0,2,−2).

**Interview / production takeaway:** A rectangular Q satisfies QᵀQ=I, but QQᵀ is generally a projection, not identity.


---

<a id="p019"></a>

### Problem 019 — Gram–Schmidt on feature directions

**Handbook formula entries:** 33.

**Question:** Orthonormalize v₁=(2,0,0), v₂=(1,2,0), v₃=(3,1,4).

**Formula / method:** Subtract prior orthogonal projections; normalize each nonzero residual.


**Detailed solution:**

1. u₁=(2,0,0), q₁=(1,0,0).

2. u₂=(1,2,0)−(1,0,0)=(0,2,0), q₂=(0,1,0).

3. u₃ subtracts (3,0,0) and (0,1,0) to give (0,0,4), q₃=(0,0,1).


**Final answer:** Q=I₃.

**Interview / production takeaway:** Near-dependence can magnify rounding; use robust QR for numerical work.


---

<a id="p020"></a>

### Problem 020 — Symmetric spectral decomposition

**Handbook formula entries:** 34,36,37.

**Question:** A=[[4,2],[2,4]]. Find normalized eigenvectors, eigenvalues, trace and determinant.

**Formula / method:** det(A−λI)=0; A=QΛQᵀ; trace=sum λ and determinant=product λ.


**Detailed solution:**

1. Characteristic polynomial=(4−λ)²−4 ⇒ λ=6,2.

2. λ=6 gives direction (1,1), λ=2 gives (1,−1); normalize by √2.

3. Trace=8; determinant=16−4=12, matching 6+2 and 6×2.


**Final answer:** Eigenvalues (6,2); axes (1,1)/√2 and (1,−1)/√2.

**Interview / production takeaway:** Symmetric problems have an orthonormal eigenbasis.


---

<a id="p021"></a>

### Problem 021 — Matrix powers via diagonalization

**Handbook formula entries:** 35.

**Question:** A=[[3,1],[0,2]]. Find A³ via eigenbasis.

**Formula / method:** A=PDP⁻¹ ⇒ A³=PD³P⁻¹.


**Detailed solution:**

1. Eigenvalue 3 has eigenvector (1,0); 2 has (−1,1).

2. P=[[1,−1],[0,1]], P⁻¹=[[1,1],[0,1]], D³=diag(27,8).

3. Multiply P D³ P⁻¹ giving rows (27,19),(0,8).


**Final answer:** ((27, 19), (0, 8)).

**Interview / production takeaway:** A diagonalizable matrix need not be symmetric.


---

<a id="p022"></a>

### Problem 022 — Rectangular SVD

**Handbook formula entries:** 38.

**Question:** A=[[3,0],[0,−4],[0,0]]. Find singular values and one SVD ordered by decreasing values.

**Formula / method:** AᵀA=V S² Vᵀ; uᵢ=Avᵢ/sᵢ.


**Detailed solution:**

1. AᵀA=diag(9,16), so s=(4,3).

2. v₁=(0,1), v₂=(1,0); Av₁=(0,−4,0), Av₂=(3,0,0).

3. Divide vectors by singular values; U columns (0,−1,0),(1,0,0), V swaps coordinates.


**Final answer:** s=(4,3); U S Vᵀ reconstructs A.

**Interview / production takeaway:** Singular values never inherit a negative sign from matrix entries.


---

<a id="p023"></a>

### Problem 023 — Best low-rank approximation

**Handbook formula entries:** 39–41.

**Question:** A=diag(8,5,2,1). Retain rank 2. Calculate Frobenius norm, spectral norm, and two truncation errors.

**Formula / method:** Keep top k singular values; error_F²=Σdiscarded s²; error₂=largest discarded s.


**Detailed solution:**

1. Rank=4. A₂=diag(8,5,0,0).

2. Original norm²=64+25+4+1=94, spectral norm 8.

3. Residual norm²=4+1=5, residual spectral norm 2.


**Final answer:** ‖A‖F=9.6953597, ‖A‖₂=8; ‖A−A₂‖F=2.236068, ‖A−A₂‖₂=2.

**Interview / production takeaway:** Optimal matrix error is not a guarantee of downstream model quality.


---

<a id="p024"></a>

### Problem 024 — Conditioning and numerical sensitivity

**Handbook formula entries:** 42.

**Question:** A=diag(100,0.01), b=(100,0.01). Solve before and after changing b₂ by 0.001; compute κ₂.

**Formula / method:** κ₂=smax/smin; x=A⁻¹b.


**Detailed solution:**

1. Base x=(1,1).

2. New b₂=.011 ⇒ x₂=1.1. Δx=(0,.1).

3. κ=100/.01=10,000; the small singular direction amplifies input perturbations.


**Final answer:** κ=10000; x′=(1,1.1), relative solution change=7.0710678%.

**Interview / production takeaway:** A matrix can be invertible but badly conditioned.


---

<a id="p025"></a>

### Problem 025 — Minimum-norm pseudoinverse

**Handbook formula entries:** 43.

**Question:** A=[2,4] (one row), b=10. Compute minimum-norm solution.

**Formula / method:** For nonzero row A, A⁺=Aᵀ/(AAᵀ).


**Detailed solution:**

1. AAᵀ=4+16=20.

2. A⁺=(.1,.2)ᵀ; multiply by 10.

3. x=(1,2) satisfies 2×1+4×2=10; null direction (−2,1) is orthogonal to x.


**Final answer:** x=(1,2), norm √5.

**Interview / production takeaway:** Infinitely many fits exist; pseudoinverse selects the minimum Euclidean norm.


---

<a id="p026"></a>

### Problem 026 — Rayleigh quotient and PSD

**Handbook formula entries:** 44.

**Question:** For C=[[5,2],[2,2]], evaluate Rayleigh quotient at x=(1,1), x=(1,0), and determine PSD.

**Formula / method:** R=xᵀCx/(xᵀx); symmetric PSD iff eigenvalues≥0.


**Detailed solution:**

1. Cx=(7,4) for (1,1); ratio 11/2=5.5.

2. For (1,0), ratio 5.

3. Trace 7, determinant 6 ⇒ eigenvalues 6 and 1, both positive.


**Final answer:** R values 5.5 and 5; SPD, max R=6.

**Interview / production takeaway:** Without unit normalization the numerator alone is unbounded.


---

<a id="p027"></a>

### Problem 027 — LU factorization and solve

**Handbook formula entries:** 45.

**Question:** Factor A=[[4,2],[6,5]] into LU without pivoting, solve Ax=(8,19).

**Formula / method:** A=LU; Ly=b then Ux=y.


**Detailed solution:**

1. Eliminate row two with multiplier 6/4=1.5; U=[[4,2],[0,2]], L=[[1,0],[1.5,1]].

2. Solve y₁=8, y₂=19−1.5×8=7.

3. Back-substitute x₂=7/2=3.5, x₁=(8−7)/4=.25.


**Final answer:** x=(.25,3.5).

**Interview / production takeaway:** Pivoting may be needed for other matrices; no pivot needed here.


---

<a id="p028"></a>

### Problem 028 — QR least-squares factorization

**Handbook formula entries:** 45.

**Question:** A columns (1,1),(1,−1), b=(8,2). Find Q,R and solve using QR.

**Formula / method:** A=QR; R x=Qᵀb.


**Detailed solution:**

1. Columns orthogonal with length √2 ⇒ Q=A/√2, R=√2 I.

2. Qᵀb=(10/√2,6/√2).

3. Divide both by √2 to get x=(5,3).


**Final answer:** x=(5,3).

**Interview / production takeaway:** QR avoids squaring condition number as normal equations do.


---

<a id="p029"></a>

### Problem 029 — Cholesky and covariance

**Handbook formula entries:** 45.

**Question:** Factor SPD C=[[9,3],[3,5]]=LLᵀ. Solve Cx=(12,8).

**Formula / method:** Lower Cholesky L₁₁=√C₁₁; L₂₁=C₂₁/L₁₁; L₂₂=√(C₂₂−L₂₁²).


**Detailed solution:**

1. L₁₁=3, L₂₁=1, L₂₂=2; L=[[3,0],[1,2]].

2. Forward solve Ly=b: y=(4,2).

3. Backward Lᵀx=y: x₂=1, x₁=(4−1)/3=1.


**Final answer:** L=[[3,0],[1,2]], x=(1,1).

**Interview / production takeaway:** Cholesky needs SPD; singular covariance may require regularization.


---

<a id="p030"></a>

### Problem 030 — Two-node PageRank

**Handbook formula entries:** 45.

**Question:** Column-stochastic M=[[0,1],[1,0]], damping .8, initial r=(1,0). Perform two iterations and compute stationary rank.

**Formula / method:** r′=.8Mr+.2(1,1)/2.


**Detailed solution:**

1. First step Mr=(0,1) ⇒ (.1,.9).

2. Second step M r₁=(.9,.1) ⇒ (.82,.18).

3. Symmetry gives stationary (.5,.5); substitute to verify.


**Final answer:** r₁=(.1,.9), r₂=(.82,.18), r*=(.5,.5).

**Interview / production takeaway:** Iteration can oscillate yet converge; teleportation reduces oscillation magnitude.


---

<a id="p031"></a>

### Problem 031 — Batched embedding projection shapes

**Handbook formula entries:** 21,198.

**Question:** Batch size 8, sequence 128, hidden 768, output projection 1024. Compute output shape and approximate GEMM FLOPs.

**Formula / method:** Flatten leading axes; FLOPs≈2mnp.


**Detailed solution:**

1. Number of token rows=8×128=1024.

2. W has shape 768×1024; output flattened 1024×1024.

3. FLOPs=2×1024×768×1024.


**Final answer:** Output (8,128,1024); 1,610,612,736 FLOPs.

**Interview / production takeaway:** This counts multiply and add as two; excludes bias and memory movement.


---

<a id="p032"></a>

### Problem 032 — Area scaling by a linear map

**Handbook formula entries:** 24,28.

**Question:** A=[[3,1],[0,2]] transforms triangle vertices (0,0),(2,0),(0,4). Find transformed area.

**Formula / method:** Area scale=∣det A∣.


**Detailed solution:**

1. Original area=½×2×4=4.

2. det A=6; transformed points (0,0),(6,0),(4,8).

3. New triangle area=½×6×8=24.


**Final answer:** Area 24 square units, scaling factor 6.

**Interview / production takeaway:** Determinant is not length scaling in every direction.


---

<a id="p033"></a>

### Problem 033 — Inconsistent versus underdetermined systems

**Handbook formula entries:** 17,18.

**Question:** Compare systems x+y=3 and 2x+2y=6 versus x+y=3 and 2x+2y=7.

**Formula / method:** Eliminate second row by subtracting twice first.


**Detailed solution:**

1. First augmented system gives 0=0, so x=3−t,y=t.

2. Second system produces 0=1, contradiction.

3. Coefficient rank is 1 in both; augmented rank 1 versus 2.


**Final answer:** First infinitely many solutions; second none.

**Interview / production takeaway:** Same coefficient matrix can have different consistency depending on RHS.


---

<a id="p034"></a>

### Problem 034 — Retrieval rank change due to norm

**Handbook formula entries:** 7,11,15.

**Question:** Query (1,0); A=(10,8), B=(2,0). Compute cosine and Euclidean distance before and after normalization.

**Formula / method:** Cosine and unit-vector distance identity.


**Detailed solution:**

1. Raw Euclidean A=√(9²+8²)=√145, B=1.

2. Cosines A=10/√164, B=1.

3. After unit normalization A distance²=2−20/√164, B distance²=0.


**Final answer:** A cosine=0.7808688, B=1; raw A distance=12.0415946, normalized A distance=0.6620139.

**Interview / production takeaway:** Ranking metrics do not become equivalent unless normalization assumptions hold.


---

<a id="p035"></a>

### Problem 035 — Nearly collinear design columns

**Handbook formula entries:** 38,42.

**Question:** X=[[1,1],[0,0.001]]. Compare condition number of X and XᵀX using computed singular values.

**Formula / method:** κ₂(XᵀX)=κ₂(X)² for full rank X.


**Detailed solution:**

1. XᵀX=[[1,1],[1,1.000001]].

2. The singular values are square roots of Gram eigenvalues: approximately √2 and .0007071.

3. Divide singular values, then square the result for Gram condition number.


**Final answer:** κ₂(X)=2000.0005; κ₂(XᵀX)≈4000002.0000008.

**Interview / production takeaway:** Solving normal equations can lose substantially more numerical accuracy.


---

<a id="p036"></a>

### Problem 036 — Projection error and Pythagoras

**Handbook formula entries:** 30,32.

**Question:** Project x=(4,3) onto x-axis. Verify decomposition of squared norm.

**Formula / method:** ‖x‖²=‖Px‖²+‖x−Px‖² for orthogonal P.


**Detailed solution:**

1. p=(4,0); residual=(0,3).

2. Dot p·r=0.

3. Squared norms: original 25, projected 16, residual 9.


**Final answer:** 25=16+9; captured energy 64%.

**Interview / production takeaway:** This identity is the geometric basis of PCA reconstruction optimality.


---

<a id="p037"></a>

### Problem 037 — Power iteration convergence

**Handbook formula entries:** 34,35.

**Question:** A=diag(5,2), start v=(1,1). Apply A twice, normalizing only at the end.

**Formula / method:** vₖ=Aᵏv₀/‖Aᵏv₀‖; ratio contracts by λ₂/λ₁.


**Detailed solution:**

1. After first multiplication (5,2), after second (25,4).

2. Norm √(625+16)=√641.

3. Second/first component ratio falls from 1 to .4 to .16.


**Final answer:** Normalized v₂=(0.9874406, 0.1579905).

**Interview / production takeaway:** Convergence in direction depends on spectral gap and initial nonzero dominant component.


---

<a id="p038"></a>

### Problem 038 — Compress a weight matrix

**Handbook formula entries:** 39,41.

**Question:** A has singular values 20,15,4,3,1. Choose rank 2 or 3 for 98% retained Frobenius energy.

**Formula / method:** Retained fraction=Σkept s²/Σall s².


**Detailed solution:**

1. Total squared energy=400+225+16+9+1=651.

2. Rank 2 retains 625/651≈96.0%; rank 3 retains 641/651.

3. Rank 3 exceeds .98, rank 2 does not.


**Final answer:** Minimum rank 3; fraction=98.4639017%.

**Interview / production takeaway:** Energy criterion does not guarantee task accuracy.


---

<a id="p039"></a>

### Problem 039 — Composition of preprocessing transforms

**Handbook formula entries:** 22,23.

**Question:** A=diag(2,3), B=[[1,1],[0,1]], x=(2,1). Compare ABx and BAx, then undo AB.

**Formula / method:** Composition acts right-to-left; inverse reverses order.


**Detailed solution:**

1. Bx=(3,1), A(Bx)=(6,3).

2. Ax=(4,3), B(Ax)=(7,3).

3. Undo AB output via A⁻¹: (3,1), then B⁻¹: (2,1).


**Final answer:** ABx=(6,3); BAx=(7,3); recovered x=(2,1).

**Interview / production takeaway:** Operator order impacts model transformations and inverses.


---

<a id="p040"></a>

### Problem 040 — Complex eigenvalues of a rotation

**Handbook formula entries:** 34.

**Question:** R=[[0,−1],[1,0]]. Find eigenvalues over complex numbers and R⁴.

**Formula / method:** Solve det(R−λI)=0.


**Detailed solution:**

1. Determinant λ²+1=0, so λ=±i.

2. R²=−I by direct multiplication.

3. R⁴=(−I)²=I; no nonzero vector remains on a real eigenline under a 90° rotation.


**Final answer:** Eigenvalues i,−i; R⁴=I.

**Interview / production takeaway:** Real matrices need not have real eigenvalues.


---


# Part 2 — Single-variable and multivariate calculus

Limits, derivatives, gradient geometry and matrix differentiation.

<a id="p041"></a>

### Problem 041 — Derivative from first principles

**Handbook formula entries:** 46.

**Question:** Find derivative of f(x)=3x² at x=2 using the definition.

**Formula / method:** f′(x)=limₕ→₀[f(x+h)−f(x)]/h.


**Detailed solution:**

1. Numerator at x=2 is 3(2+h)²−12.

2. Expand: 12h+3h²; divide by nonzero h to obtain 12+3h.

3. Take limit h→0.


**Final answer:** f′(2)=12.

**Interview / production takeaway:** Do not substitute h=0 before canceling the denominator.


---

<a id="p042"></a>

### Problem 042 — Power and sum differentiation

**Handbook formula entries:** 47,48.

**Question:** Given L(w)=4w⁵−3w²+7w+9, calculate L′(2).

**Formula / method:** Derivative of cwᵃ is cawᵃ⁻¹; constant derivative zero.


**Detailed solution:**

1. Differentiate term by term: 20w⁴−6w+7.

2. At w=2: 20×16−12+7.

3. Sum =315.


**Final answer:** 315.

**Interview / production takeaway:** A loss value and its gradient are different quantities.


---

<a id="p043"></a>

### Problem 043 — Exponential sensitivity

**Handbook formula entries:** 49.

**Question:** f(t)=2e^(0.5t)+3·2ᵗ. Compute f′(2).

**Formula / method:** d/dt e^(at)=ae^(at); d/dt bᵗ=bᵗ ln b.


**Detailed solution:**

1. Differentiate to e^(0.5t)+3·2ᵗ ln 2.

2. At t=2: e+12 ln 2.

3. Evaluate the sum.


**Final answer:** 11.036048.

**Interview / production takeaway:** Exponential gradients can grow rapidly and overflow at large inputs.


---

<a id="p044"></a>

### Problem 044 — Logarithmic loss derivative

**Handbook formula entries:** 50.

**Question:** f(x)=ln x+log₂ x. Compute derivative at x=4.

**Formula / method:** d ln x/dx=1/x; d logₐ x/dx=1/(x ln a).


**Detailed solution:**

1. Domain x>0.

2. f′(4)=1/4+1/(4 ln 2).

3. Evaluate both terms and add.


**Final answer:** 0.6106738.

**Interview / production takeaway:** Changing log base changes scale of derivatives and information units.


---

<a id="p045"></a>

### Problem 045 — Trigonometric positional sensitivity

**Handbook formula entries:** 51.

**Question:** f(θ)=2sin θ−cos θ+tan θ. Find derivative at θ=π/4.

**Formula / method:** sin′=cos; cos′=−sin; tan′=sec².


**Detailed solution:**

1. f′=2cos θ+sin θ+sec² θ.

2. At π/4 sin=cos=√2/2, sec²=2.

3. Add 3√2/2+2.


**Final answer:** 4.1213203.

**Interview / production takeaway:** Derivatives assume radians, not degrees.


---

<a id="p046"></a>

### Problem 046 — Product rule for gated activation

**Handbook formula entries:** 52.

**Question:** g(x)=x³e^(−x). Calculate g′(2).

**Formula / method:** (uv)′=u′v+uv′.


**Detailed solution:**

1. u′=3x²; v′=−e^(−x).

2. g′=e^(−x)(3x²−x³).

3. At 2, bracket=12−8=4.


**Final answer:** 0.5413411.

**Interview / production takeaway:** Derivative of product is not product of derivatives.


---

<a id="p047"></a>

### Problem 047 — Quotient rule in normalized feature

**Handbook formula entries:** 53.

**Question:** f(x)=(x²+1)/(x+2), compute f′(1).

**Formula / method:** (u/v)′=(u′v−uv′)/v².


**Detailed solution:**

1. At x=1, u=2,u′=2,v=3,v′=1.

2. Numerator=2×3−2×1=4.

3. Denominator=9.


**Final answer:** 4/9 ≈ 0.4444444.

**Interview / production takeaway:** Denominator cannot be zero.


---

<a id="p048"></a>

### Problem 048 — Chain rule with nested nonlinearities

**Handbook formula entries:** 54.

**Question:** f(x)=ln(1+(2x+1)²). Find derivative at x=1.

**Formula / method:** Outer derivative 1/u; inner derivative via chain.


**Detailed solution:**

1. Let v=2x+1, u=1+v². At x=1, v=3,u=10.

2. dv/dx=2, du/dv=2v=6.

3. Multiply (1/10)×6×2.


**Final answer:** 1.2.

**Interview / production takeaway:** Each dependency contributes its local derivative.


---

<a id="p049"></a>

### Problem 049 — Fundamental theorem: accumulated request rate

**Handbook formula entries:** 55.

**Question:** Requests arrive at deterministic rate r(t)=2t+3 per second for 0≤t≤4. Find accumulated requests and instantaneous derivative at t=4.

**Formula / method:** N(t)=∫₀ᵗr(s)ds; N′(t)=r(t).


**Detailed solution:**

1. Integrate 2s+3 to s²+3s.

2. Evaluate 4²+3×4=28.

3. At t=4, r=11 requests/s.


**Final answer:** 28 requests; instantaneous rate 11 requests/s.

**Interview / production takeaway:** The integral is an accumulated quantity, not average rate.


---

<a id="p050"></a>

### Problem 050 — Power and reciprocal integration

**Handbook formula entries:** 56.

**Question:** Compute ∫₁³(2x²+1/x) dx.

**Formula / method:** Antiderivative 2x³/3+ln x.


**Detailed solution:**

1. At 3: 18+ln 3.

2. At 1: 2/3.

3. Subtract lower endpoint.


**Final answer:** 18.4319456.

**Interview / production takeaway:** Use positive domain for ln x, or ln∣x∣ more generally.


---

<a id="p051"></a>

### Problem 051 — Integration by parts for density moments

**Handbook formula entries:** 57.

**Question:** Compute ∫₀² x e^(−x) dx.

**Formula / method:** ∫u dv=uv−∫v du.


**Detailed solution:**

1. Choose u=x, dv=e^(−x)dx, then du=dx,v=−e^(−x).

2. Antiderivative=−xe^(−x)−e^(−x).

3. Evaluate at 2 and 0: 1−3e^(−2).


**Final answer:** 0.5939942.

**Interview / production takeaway:** Integration by parts is useful for expected values under exponential laws.


---

<a id="p052"></a>

### Problem 052 — Gradient and directional derivative

**Handbook formula entries:** 58,59.

**Question:** f(x,y)=2x²+xy+3y². Evaluate gradient at (1,2) and derivative along (−3/5,4/5).

**Formula / method:** ∇f=(4x+y,x+6y); Dᵤ f=∇f·u.


**Detailed solution:**

1. At point, gradient=(6,13).

2. Direction length √(.36+.64)=1.

3. Dot=6×(−.6)+13×.8=−3.6+10.4.


**Final answer:** Gradient (6,13); directional derivative 6.8.

**Interview / production takeaway:** Unit direction is necessary for rate per Euclidean distance.


---

<a id="p053"></a>

### Problem 053 — Jacobian of a feature map

**Handbook formula entries:** 60.

**Question:** g(x,y,z)=(xy+z²,x+eʸ). Find J at (2,0,3).

**Formula / method:** Jᵢⱼ=∂gᵢ/∂xⱼ, output dimensions by input dimensions.


**Detailed solution:**

1. First output derivatives (y,x,2z).

2. Second output derivatives (1,eʸ,0).

3. Substitute point: rows (0,2,6),(1,1,0).


**Final answer:** J=[[0,2,6],[1,1,0]], shape 2×3.

**Interview / production takeaway:** Rows correspond to outputs in this convention.


---

<a id="p054"></a>

### Problem 054 — Stationary-point classification

**Handbook formula entries:** 61,62.

**Question:** f(x,y)=x²+4xy+2y². Classify stationary point at origin.

**Formula / method:** H contains second partials; D=fxx fyy−fxy².


**Detailed solution:**

1. ∇f=(2x+4y,4x+4y), zero at origin.

2. H=[[2,4],[4,4]].

3. D=2×4−4²=−8, negative; curvature has both signs.


**Final answer:** Saddle point.

**Interview / production takeaway:** Positive diagonal alone does not imply PSD.


---

<a id="p055"></a>

### Problem 055 — Strict minimum classification

**Handbook formula entries:** 61,62.

**Question:** f(x,y)=3x²−2xy+2y²−4x−2y. Find stationary point and classify.

**Formula / method:** Solve ∇f=0; Hessian SPD ⇒ strict global minimum for quadratic.


**Detailed solution:**

1. Equations 6x−2y=4, −2x+4y=2.

2. From first y=3x−2; substitute −2x+12x−8=2 ⇒ x=1,y=1.

3. H=[[6,−2],[−2,4]], determinant 20>0 and leading diagonal 6>0.


**Final answer:** Minimum at (1,1), f(1,1)=−3.

**Interview / production takeaway:** For a nonquadratic problem a local Hessian test proves only local behavior.


---

<a id="p056"></a>

### Problem 056 — Total derivative along a training path

**Handbook formula entries:** 63.

**Question:** z=x²y+y², x=t², y=2t. Compute dz/dt at t=1.

**Formula / method:** dz/dt=zₓ x′+zᵧ y′.


**Detailed solution:**

1. At t=1, x=1,y=2, x′=2,y′=2.

2. zₓ=2xy=4, zᵧ=x²+2y=5.

3. Total derivative=4×2+5×2.


**Final answer:** 18.

**Interview / production takeaway:** Holding y fixed would miss part of the dependence on t.


---

<a id="p057"></a>

### Problem 057 — Jacobian composition

**Handbook formula entries:** 64.

**Question:** g(x,y)=(x+y,x−y), f(u,v)=(uv,u²). Compute J(f∘g) at (3,1).

**Formula / method:** Jcomposition=Jf Jg.


**Detailed solution:**

1. g(3,1)=(4,2), Jg=[[1,1],[1,−1]].

2. Jf=[[v,u],[2u,0]]=[[2,4],[8,0]].

3. Multiply to rows (6,−2),(8,8).


**Final answer:** J=[[6,−2],[8,8]].

**Interview / production takeaway:** Multiplication order follows the graph, not verbal order alone.


---

<a id="p058"></a>

### Problem 058 — Reverse-mode vector–Jacobian product

**Handbook formula entries:** 65.

**Question:** A vector map has Jacobian J=[[1,2],[3,4],[−1,1]]. Upstream gradient is (2,−1,3). Compute input gradient.

**Formula / method:** ∇ₓL=Jᵀg.


**Detailed solution:**

1. First coordinate=1×2+3×(−1)+(−1)×3=−4.

2. Second coordinate=2×2+4×(−1)+1×3=3.

3. Output has input dimension two.


**Final answer:** (−4,3).

**Interview / production takeaway:** Reverse-mode does not require an explicit dense Jacobian in production.


---

<a id="p059"></a>

### Problem 059 — Linear approximation of log

**Handbook formula entries:** 66.

**Question:** Approximate ln(2.03) near x=2 and calculate absolute error.

**Formula / method:** f(a+h)≈f(a)+f′(a)h.


**Detailed solution:**

1. a=2,h=.03; f(a)=ln2, f′=.5.

2. Linearized value=ln2+.015.

3. Compare to ln(2.03).


**Final answer:** Approx 0.7081472, error 0.0001114.

**Interview / production takeaway:** Local approximations worsen as step grows.


---

<a id="p060"></a>

### Problem 060 — Second-order Taylor of a quadratic loss

**Handbook formula entries:** 67.

**Question:** f(x,y)=x²+xy+2y², base (1,1), step h=(.1,−.2). Find first- and second-order predictions.

**Formula / method:** f+hᵀ∇f+½hᵀHh.


**Detailed solution:**

1. Base f=4; gradient=(3,5); linear term .3−1=−.7.

2. H=[[2,1],[1,4]], quadratic term=.01−.02+.08=.07.

3. First-order=3.3; second-order=3.37, equal to exact f(1.1,.8).


**Final answer:** 3.3 versus 3.37 (exact).

**Interview / production takeaway:** Quadratic Taylor is exact for quadratic functions.


---

<a id="p061"></a>

### Problem 061 — Maclaurin approximation to exponential

**Handbook formula entries:** 68,69.

**Question:** Approximate e^0.2 with degree 3 and compute relative error.

**Formula / method:** 1+x+x²/2+x³/6.


**Detailed solution:**

1. Terms 1,.2,.02,.0013333.

2. Sum 1.2213333.

3. Compare exact exp(.2) and divide absolute error by exact value.


**Final answer:** Approx 1.2213333, relative error 0.005684%.

**Interview / production takeaway:** Truncating series is an approximation, not an equality.


---

<a id="p062"></a>

### Problem 062 — Logarithm series accuracy

**Handbook formula entries:** 69.

**Question:** Estimate ln(1.25) using first three terms.

**Formula / method:** ln(1+x)=x−x²/2+x³/3−… for ∣x∣<1.


**Detailed solution:**

1. x=.25; terms .25, −.03125, .005208333.

2. Sum .223958333.

3. Actual ln(1.25)≈.223143551; alternating error below next term .25⁴/4.


**Final answer:** Approx 0.2239583, absolute error 0.0008148.

**Interview / production takeaway:** Check radius of convergence before applying an infinite series.


---

<a id="p063"></a>

### Problem 063 — Gradient of linear plus norm penalty

**Handbook formula entries:** 70,71.

**Question:** L(w)=aᵀw+0.25‖w‖², a=(2,−1), w=(4,6). Compute gradient.

**Formula / method:** ∇(aᵀw)=a; ∇‖w‖²=2w.


**Detailed solution:**

1. Linear gradient=(2,−1).

2. Penalty gradient=.5w=(2,3).

3. Add componentwise.


**Final answer:** (4,2).

**Interview / production takeaway:** Regularization coefficient and factor of two depend on convention.


---

<a id="p064"></a>

### Problem 064 — Gradient with nonsymmetric quadratic

**Handbook formula entries:** 72.

**Question:** A=[[2,3],[−1,4]], x=(1,2). Find gradient of xᵀAx.

**Formula / method:** ∇= (A+Aᵀ)x.


**Detailed solution:**

1. A+Aᵀ=[[4,2],[2,8]].

2. Multiply by x giving (4+4,2+16).

3. The antisymmetric part cancels in xᵀAx.


**Final answer:** (8,18).

**Interview / production takeaway:** 2Ax is correct only when A is symmetric (or its asymmetry vanishes along x).


---

<a id="p065"></a>

### Problem 065 — Least-squares gradient and Hessian

**Handbook formula entries:** 73.

**Question:** A=[[1,2],[2,1]], b=(5,4), x=(1,1). For half squared residual compute gradient and Hessian.

**Formula / method:** g=Aᵀ(Ax−b); H=AᵀA.


**Detailed solution:**

1. Ax=(3,3), residual=(−2,−1).

2. g=(−4,−5).

3. Gram matrix=[[5,4],[4,5]].


**Final answer:** g=(−4,−5), H=[[5,4],[4,5]].

**Interview / production takeaway:** Using full squared loss instead would double both.


---

<a id="p066"></a>

### Problem 066 — Log-determinant gradient

**Handbook formula entries:** 74.

**Question:** X=[[4,1],[1,2]] has positive determinant. Calculate logdet and its gradient.

**Formula / method:** ∇X ln det X=X⁻ᵀ.


**Detailed solution:**

1. det X=8−1=7.

2. Inverse=(1/7)[[2,−1],[−1,4]].

3. X is symmetric so transpose does not change inverse.


**Final answer:** logdet=1.9459101; gradient=((0.2857143, -0.1428571), (-0.1428571, 0.5714286)).

**Interview / production takeaway:** Log determinant is undefined as a real log for nonpositive determinant.


---

<a id="p067"></a>

### Problem 067 — Trace differential numerical perturbation

**Handbook formula entries:** 75.

**Question:** A=[[1,2],[3,4]], B=[[2,1],[0,3]], perturb dA=[[.1,0],[0,−.2]], dB=0. Find trace change.

**Formula / method:** d tr(AB)=tr(dA B)+tr(A dB).


**Detailed solution:**

1. dA B has rows (.2,.1),(0,−.6).

2. Trace=.2−.6=−.4.

3. Because B is fixed and dependence linear, this differential equals exact finite change.


**Final answer:** −0.4.

**Interview / production takeaway:** Trace derivatives are convenient for matrix-shaped variables.


---

<a id="p068"></a>

### Problem 068 — Inverse differential

**Handbook formula entries:** 76.

**Question:** A=diag(2,5), dA=diag(.02,−.05). Approximate inverse change, compare exact.

**Formula / method:** dA⁻¹=−A⁻¹(dA)A⁻¹.


**Detailed solution:**

1. A⁻¹=diag(.5,.2).

2. First-order changes −.5²×.02=−.005 and −.2²×(−.05)=.002.

3. Exact changes 1/2.02−.5 and 1/4.95−.2.


**Final answer:** Predicted (−.005,.002); exact (-0.0049505,0.0020202).

**Interview / production takeaway:** The differential is first-order, not an exact inverse identity for finite perturbations.


---

<a id="p069"></a>

### Problem 069 — Backprop through batched affine layer

**Handbook formula entries:** 77.

**Question:** X=[[1,2],[3,0]], W=[[2,1],[0,−1]], upstream G=[[1,−2],[3,4]]. Calculate dW,dX,db.

**Formula / method:** dW=XᵀG; dX=GWᵀ; db=Gᵀ1.


**Detailed solution:**

1. XᵀG rows (1+9,−2+12),(2,−4).

2. GWᵀ rows (2−2,2),(6+4,−4).

3. Sum upstream across batch rows: (4,2).


**Final answer:** dW=((10, 10), (2, -4)), dX=((0, 2), (10, -4)), db=(4,2).

**Interview / production takeaway:** Use matching tensor shapes to catch transpose errors.


---

<a id="p070"></a>

### Problem 070 — Finite difference gradient check

**Handbook formula entries:** 78.

**Question:** f(x)=x³, x=2,h=.01. Compute central finite difference and compare analytic derivative.

**Formula / method:** [f(x+h)−f(x−h)]/(2h).


**Detailed solution:**

1. Evaluate 2.01³ and 1.99³.

2. Subtract and divide by .02; cubic expansion gives 3x²+h².

3. Analytic derivative at x=2 is 12.


**Final answer:** Central estimate 12.0001; error .0001.

**Interview / production takeaway:** Smaller h lowers truncation error until finite precision cancellation dominates.


---

<a id="p071"></a>

### Problem 071 — Hessian–vector product without full inverse

**Handbook formula entries:** 78.

**Question:** f(x,y)=x²+3xy+4y², v=(2,−1). Calculate Hv.

**Formula / method:** H=[[2,3],[3,8]]; Hv=∇(∇f·v).


**Detailed solution:**

1. Gradient=(2x+3y,3x+8y).

2. Dot with v gives 2(2x+3y)−(3x+8y)=x−2y.

3. Differentiate scalar: (1,−2); direct multiply matches.


**Final answer:** Hv=(1,−2).

**Interview / production takeaway:** HVP avoids storing the p×p Hessian for large neural networks.


---


# Part 3 — Optimization, regression and numerical conditioning

Gradient-based training, statistical regression and constrained allocation.

<a id="p072"></a>

### Problem 072 — Gradient descent with three updates

**Handbook formula entries:** 79.

**Question:** Minimize L(w)=3(w−2)² starting w₀=0, η=.1. Calculate three updates and losses.

**Formula / method:** w′=w−η·6(w−2).


**Detailed solution:**

1. w₁=0−.1(−12)=1.2; L₁=3(.8)²=1.92.

2. w₂=1.2−.1(−4.8)=1.68; L₂=.3072.

3. w₃=1.68−.1(−1.92)=1.872; L₃=.049152.


**Final answer:** w₃=1.872; loss .049152.

**Interview / production takeaway:** Gradient descent contracts the error by 1−6η=.4 in this quadratic.


---

<a id="p073"></a>

### Problem 073 — Mini-batch gradient averaging

**Handbook formula entries:** 80.

**Question:** Four example gradients are (2,−1),(0,3),(−2,2),(4,0). Starting θ=(1,1), perform η=.2 update.

**Formula / method:** g=(1/B)Σgᵢ; θ′=θ−ηg.


**Detailed solution:**

1. Sum components (4,4).

2. Average by four: g=(1,1).

3. Subtract .2g from θ.


**Final answer:** θ′=(.8,.8).

**Interview / production takeaway:** Summing instead of averaging changes effective learning rate by batch size.


---

<a id="p074"></a>

### Problem 074 — Momentum across two steps

**Handbook formula entries:** 81.

**Question:** θ₀=5,v₀=0, β=.8, η=.1, gradients 3 then −1. Use unnormalized momentum convention.

**Formula / method:** vₜ=βvₜ₋₁+gₜ; θ′=θ−ηv.


**Detailed solution:**

1. v₁=3, θ₁=4.7.

2. v₂=.8×3−1=1.4.

3. θ₂=4.7−.14.


**Final answer:** θ₂=4.56; v₂=1.4.

**Interview / production takeaway:** The historical velocity can keep moving in the previous direction despite a sign change.


---

<a id="p075"></a>

### Problem 075 — AdaGrad adaptive coordinate step

**Handbook formula entries:** 82.

**Question:** θ=(2,2), prior accumulators s=(4,1), g=(−2,1), η=.2. Ignore ε.

**Formula / method:** s′=s+g²; θ′=θ−ηg/√s′.


**Detailed solution:**

1. New accumulators (8,2).

2. First update =−.2(−2)/√8=+.141421.

3. Second update=−.2/√2=−.141421.


**Final answer:** θ′=(2.1414214, 1.8585786).

**Interview / production takeaway:** AdaGrad's accumulated squares never decrease.


---

<a id="p076"></a>

### Problem 076 — RMSProp with decay

**Handbook formula entries:** 83.

**Question:** θ=1.5, s_prev=.25, g=−1.5, β=.9, η=.01. Ignore ε.

**Formula / method:** s′=βs+(1−β)g².


**Detailed solution:**

1. s′=.9×.25+.1×2.25=.45.

2. Adaptive gradient=−1.5/√.45.

3. Subtract .01 times adaptive gradient.


**Final answer:** θ′=1.5223607, s′=.45.

**Interview / production takeaway:** Unlike AdaGrad, old squared gradients gradually decay.


---

<a id="p077"></a>

### Problem 077 — Adam bias correction at first step

**Handbook formula entries:** 84–87.

**Question:** θ₀=3, g₁=−4, β₁=.9, β₂=.99, η=.02; moment states zero, ignore ε.

**Formula / method:** Compute m,v, then divide by (1−βᵗ), update with m̂/√v̂.


**Detailed solution:**

1. m₁=.1×(−4)=−.4; v₁=.01×16=.16.

2. m̂₁=−4; v̂₁=16.

3. θ₁=3−.02(−4/4).


**Final answer:** θ₁=3.02.

**Interview / production takeaway:** Failing to correct moment bias makes early steps differ from intended Adam.


---

<a id="p078"></a>

### Problem 078 — Two-step AdamW with changing gradients

**Handbook formula entries:** 84–88.

**Question:** θ₀=1, gradients 2 then 1, β₁=.5, β₂=.5, η=.1, λ=.2, ε≈0. Compute θ₂.

**Formula / method:** θ′=(1−ηλ)θ−η m̂/√v̂.


**Detailed solution:**

1. Step 1: m=1,v=2; corrected m̂=2,v̂=4; θ₁=.98−.1=.88.

2. Step 2: m=.5×1+.5×1=1, v=.5×2+.5×1=1.5. Bias denominator .75 gives m̂=4/3,v̂=2.

3. θ₂=.98×.88−.1(4/3)/√2.


**Final answer:** 0.7681191.

**Interview / production takeaway:** Weight decay is separate from adaptive gradient scaling.


---

<a id="p079"></a>

### Problem 079 — Global norm clipping

**Handbook formula entries:** 89.

**Question:** Gradient g=(6,−8,0), maximum norm 2.5. Clip and find update for η=.1.

**Formula / method:** g′=g min(1,c/‖g‖).


**Detailed solution:**

1. Original norm √(36+64)=10.

2. Scale factor 2.5/10=.25; g′=(1.5,−2,0).

3. Update Δθ=−.1g′=(−.15,.2,0).


**Final answer:** Clipped norm 2.5; Δθ=(−.15,.2,0).

**Interview / production takeaway:** Global norm clipping preserves direction; elementwise clipping does not.


---

<a id="p080"></a>

### Problem 080 — Compare regularization objectives

**Handbook formula entries:** 90,91.

**Question:** Task loss=2.4, w=(−2,0,3), λ=.1. Calculate total objective with L1 and squared L2.

**Formula / method:** L_total=L_task+λR; L1=Σabs(w), L2²=Σw².


**Detailed solution:**

1. L1=2+0+3=5, penalty .5.

2. Squared L2=4+0+9=13, penalty 1.3.

3. Add each to task loss.


**Final answer:** L1 objective 2.9; squared L2 objective 3.7.

**Interview / production takeaway:** Do not infer which regularizer is better from single numerical loss comparison.


---

<a id="p081"></a>

### Problem 081 — L1 sparsity via subgradient

**Handbook formula entries:** 91.

**Question:** Minimize .5(w−.4)²+.6∣w∣. Also repeat with data coefficient 1.4 instead of .4.

**Formula / method:** For .5(w−a)²+λ∣w∣, solution sign(a)max(∣a∣−λ,0).


**Detailed solution:**

1. At zero, task gradient −.4; penalty subgradient interval [−.6,.6] can cancel it.

2. Thus first minimizer w=0.

3. For a=1.4 and positive w, stationary equation w−1.4+.6=0 ⇒ w=.8.


**Final answer:** 0 and .8.

**Interview / production takeaway:** L1 admits exact zeros because of its nondifferentiable kink.


---

<a id="p082"></a>

### Problem 082 — Numerical convexity test

**Handbook formula entries:** 92.

**Question:** For f(x)=x² and h(x)=−x², take x=−2,y=4,t=.25. Check convexity inequality at these points.

**Formula / method:** f(tx+(1−t)y)≤tf(x)+(1−t)f(y).


**Detailed solution:**

1. Mixture z=.25(−2)+.75×4=2.5.

2. For f: left 6.25, right .25×4+.75×16=13.

3. For h: left −6.25, right −13; inequality fails.


**Final answer:** Convex inequality holds for f at these points; violated by h.

**Interview / production takeaway:** One successful test does not establish global convexity.


---

<a id="p083"></a>

### Problem 083 — Smoothness and strong convexity constants

**Handbook formula entries:** 93,94.

**Question:** For f(x)=.5xᵀdiag(2,8)x, find exact global L and m, then bound gradient difference between x=(1,1), y=(0,0).

**Formula / method:** For SPD quadratic L=λmax, m=λmin.


**Detailed solution:**

1. H eigenvalues 2,8, so L=8,m=2.

2. g(x)=(2,8), g(y)=0; difference norm √68.

3. Input distance √2; L bound 8√2, and √68≤8√2.


**Final answer:** L=8,m=2; gradient difference 8.2462113, upper bound 11.3137085.

**Interview / production takeaway:** Smoothness and strong convexity are separate concepts.


---

<a id="p084"></a>

### Problem 084 — Descent lemma on a scalar quadratic

**Handbook formula entries:** 95.

**Question:** f(x)=2x², x=3,y=2.5. Calculate descent lemma bound with L=4 and actual f(y).

**Formula / method:** f(y)≤f(x)+f′(x)(y−x)+L(y−x)²/2.


**Detailed solution:**

1. f(x)=18, gradient 12, step −.5.

2. Linear contribution −6; quadratic bound 4×.25/2=.5.

3. Upper bound 18−6+.5=12.5; actual 2×6.25=12.5.


**Final answer:** Bound and actual both 12.5.

**Interview / production takeaway:** For this exact quadratic, the smoothness bound is tight.


---

<a id="p085"></a>

### Problem 085 — Stable learning rate range

**Handbook formula entries:** 96.

**Question:** Quadratic Hessian eigenvalues 1,4,20. Compare η=.08 and η=.12; find coordinate multipliers.

**Formula / method:** All eigen-directions stable iff 0<η<2/λmax.


**Detailed solution:**

1. Threshold=2/20=.1.

2. At .08 multipliers=(.92,.68,−.6); magnitudes below one.

3. At .12 multipliers=(.88,.52,−1.4); largest direction diverges.


**Final answer:** η=.08 stable, .12 unstable.

**Interview / production takeaway:** A negative multiplier within magnitude one causes damped oscillation, not necessarily divergence.


---

<a id="p086"></a>

### Problem 086 — Newton's method on a quadratic

**Handbook formula entries:** 97.

**Question:** f(x,y)=2x²+y²−8x+6y. Start (0,0) and perform one Newton step.

**Formula / method:** HΔ=−g; x′=x+Δ.


**Detailed solution:**

1. Gradient at origin=(−8,6), Hessian diag(4,2).

2. Solve 4Δx=8 and 2Δy=−6.

3. New point (2,−3); gradient zero.


**Final answer:** (2,−3), f=−17.

**Interview / production takeaway:** Newton reaches the optimum in one step for this exact SPD quadratic.


---

<a id="p087"></a>

### Problem 087 — Equality-constrained resource allocation

**Handbook formula entries:** 98.

**Question:** Minimize x²+2y² subject to x+y=9. Compute optimum and multiplier.

**Formula / method:** L=f−λ(x+y−9); 2x=λ,4y=λ.


**Detailed solution:**

1. 2x=4y ⇒ x=2y.

2. Substitute 3y=9 ⇒ y=3,x=6.

3. λ=12, objective 36+18=54; positive-definite quadratic on feasible line.


**Final answer:** x=6,y=3, λ=12, minimum 54.

**Interview / production takeaway:** A multiplier is sensitivity of optimal objective under suitable regularity and sign convention.


---

<a id="p088"></a>

### Problem 088 — KKT for capped allocation

**Handbook formula entries:** 99.

**Question:** Minimize (x−5)² subject to x≤3. Compute KKT solution and multiplier.

**Formula / method:** g=x−3≤0, L=f+λg; λ≥0, λg=0.


**Detailed solution:**

1. Unconstrained optimum 5 infeasible. Active boundary x=3.

2. Stationarity 2(3−5)+λ=0 ⇒ λ=4.

3. Feasible x=3, λ≥0, slackness 4×0=0.


**Final answer:** x*=3, λ*=4, minimum 4.

**Interview / production takeaway:** The inactive/active distinction matters; equality constraint treatment alone is insufficient.


---

<a id="p089"></a>

### Problem 089 — Multifeature regression prediction

**Handbook formula entries:** 100.

**Question:** w=(1.5,−.2,3), b=4, x=(10,5,2). Compute prediction.

**Formula / method:** ŷ=wᵀx+b.


**Detailed solution:**

1. Products 15,−1,6.

2. Sum 20.

3. Add intercept 4.


**Final answer:** 24.

**Interview / production takeaway:** Align feature order and scaling with training pipeline.


---

<a id="p090"></a>

### Problem 090 — Fit imperfect simple linear regression

**Handbook formula entries:** 101.

**Question:** Observations (1,2),(2,4),(3,5),(4,8). Find slope and intercept.

**Formula / method:** w=Σ centered x·centered y/Σ centered x², b=ȳ−wx̄.


**Detailed solution:**

1. x̄=2.5,ȳ=4.75; centered x=(−1.5,−.5,.5,1.5).

2. Cross-sum=4.125+.375+.125+4.875=9.5; denominator=5.

3. Slope=1.9; intercept=4.75−1.9×2.5=0.


**Final answer:** ŷ=1.9x.

**Interview / production takeaway:** Slope is covariance divided by variance using consistent denominators.


---

<a id="p091"></a>

### Problem 091 — Compare regression metrics

**Handbook formula entries:** 102.

**Question:** For actual (2,6,8,10), predicted (3,4,8,14), calculate MAE, MSE and RMSE.

**Formula / method:** MAE=mean abs(error), MSE=mean(error²), RMSE=√MSE.


**Detailed solution:**

1. Residuals (−1,2,0,−4); absolute sum=7.

2. Squared sum=1+4+0+16=21.

3. Divide by n=4, then take square root for RMSE.


**Final answer:** MAE=1.75, MSE=5.25, RMSE=2.2912878.

**Interview / production takeaway:** MSE emphasizes large residuals; RMSE restores original units.


---

<a id="p092"></a>

### Problem 092 — OLS using normal equations

**Handbook formula entries:** 103.

**Question:** Design X=[[1,0],[1,1],[1,2]], y=(1,3,4). Solve intercept and slope.

**Formula / method:** XᵀXβ=Xᵀy.


**Detailed solution:**

1. Gram=[[3,3],[3,5]], RHS=(8,11).

2. Subtract first equation from second: 2β₁=3 ⇒ slope 1.5.

3. Intercept=(8−4.5)/3=7/6.


**Final answer:** β=(7/6,1.5); predictions (7/6,8/3,25/6).

**Interview / production takeaway:** Residuals sum to zero in intercept OLS, not necessarily in every regression.


---

<a id="p093"></a>

### Problem 093 — Ridge regularization in independent directions

**Handbook formula entries:** 104.

**Question:** X=diag(2,1), y=(6,4), λ=2. Find w minimizing SSE+λ‖w‖².

**Formula / method:** w=(XᵀX+λI)⁻¹Xᵀy.


**Detailed solution:**

1. XᵀX=diag(4,1), RHS=(12,4).

2. Regularized curvatures (6,3).

3. Divide: w=(2,4/3); unregularized (3,4).


**Final answer:** w=(2,4/3).

**Interview / production takeaway:** Ridge shrinks weak directions more; an intercept is often excluded from decay.


---

<a id="p094"></a>

### Problem 094 — Gauss–Newton versus damped update

**Handbook formula entries:** 105.

**Question:** Nonlinear prediction f(θ)=θ², y=9, θ=2. Compare undamped and λ=4 update.

**Formula / method:** Δ=(JᵀJ+λI)⁻¹Jᵀr, r=y−f.


**Detailed solution:**

1. f=4,r=5,J=4; J²=16,Jr=20.

2. Undamped Δ=20/16=1.25, θ′=3.25.

3. Damped Δ=20/20=1, θ′=3; exact positive root for this setup.


**Final answer:** θ_GN=3.25, θ_LM=3.

**Interview / production takeaway:** Damping improves this particular step, not a universal guarantee.


---

<a id="p095"></a>

### Problem 095 — R² and adjusted R² from sums

**Handbook formula entries:** 106.

**Question:** Model with n=20, p=3 predictors (intercept separate), SSE=30, SST=100. Calculate both metrics.

**Formula / method:** R²=1−SSE/SST; adjusted=1−(1−R²)(n−1)/(n−p−1).


**Detailed solution:**

1. R²=1−.3=.7.

2. Degrees correction factor=19/16.

3. Adjusted R²=1−.3×19/16.


**Final answer:** R²=.7; adjusted .64375.

**Interview / production takeaway:** Adjusted R² penalizes predictor count; it is not validation accuracy.


---

<a id="p096"></a>

### Problem 096 — Negative out-of-sample R²

**Handbook formula entries:** 106.

**Question:** Test y=(1,3,5), prediction=(7,7,7). Compare with mean predictor.

**Formula / method:** SST=Σ(y−ȳ)²; R²=1−SSE/SST.


**Detailed solution:**

1. Mean=3; SST=4+0+4=8.

2. Prediction errors (−6,−4,−2); SSE=36+16+4=56.

3. R²=1−56/8.


**Final answer:** −6.

**Interview / production takeaway:** Negative test R² means worse than the test mean baseline under this definition.


---

<a id="p097"></a>

### Problem 097 — Unequal microbatch gradient accumulation

**Handbook formula entries:** 80,79.

**Question:** Microbatch A has 3 samples with mean gradient (2,1), B has 1 sample with mean (−2,5). Find correct global mean, update θ=(0,0), η=.1.

**Formula / method:** Weighted mean=(n₁g₁+n₂g₂)/(n₁+n₂).


**Detailed solution:**

1. Convert means to sums: A=(6,3), B=(−2,5).

2. Sum (4,8), divide by four ⇒ (1,2).

3. Update (−.1,−.2); unweighted mean would be (0,3).


**Final answer:** g=(1,2), θ′=(−.1,−.2).

**Interview / production takeaway:** Unequal microbatches must be weighted by actual number of training examples or scored tokens.


---

<a id="p098"></a>

### Problem 098 — Ill-conditioning and slow GD

**Handbook formula entries:** 96,42.

**Question:** H=diag(1,100), use η=.01 from x=(1,1). How many updates until first component ≤.1?

**Formula / method:** xᵢ,t=(1−ηλᵢ)ᵗxᵢ,0.


**Detailed solution:**

1. Second coordinate vanishes after one step. First shrinks by .99.

2. Solve .99ᵗ≤.1 ⇒ t≥ln(.1)/ln(.99).

3. Round upward to integer.


**Final answer:** 230 updates; κ=100.

**Interview / production takeaway:** Fast directions can converge while slow directions remain far from optimum.


---

<a id="p099"></a>

### Problem 099 — Indefinite Newton direction

**Handbook formula entries:** 97,96.

**Question:** At w=1 for f(w)=−w², compute Newton and GD η=.1 steps. Compare loss.

**Formula / method:** Newton w′=w−f′/f″; GD w′=w−ηf′.


**Detailed solution:**

1. f′=−2,f″=−2; Newton w′=1−1=0, f=0.

2. GD w′=1+.2=1.2, f=−1.44.

3. Starting f=−1, Newton increases objective and reaches a maximum.


**Final answer:** Newton 0 (maximum); GD 1.2 (lower loss).

**Interview / production takeaway:** Newton solves stationary equations; indefinite Hessians do not guarantee descent.


---

<a id="p100"></a>

### Problem 100 — Ridge improves condition number

**Handbook formula entries:** 104,42.

**Question:** Gram matrix H=diag(100,0.01), add ridge λ=.99. Compute original and regularized condition numbers.

**Formula / method:** κ₂(H+λI)=(λmax+λ)/(λmin+λ).


**Detailed solution:**

1. Original ratio 100/.01=10,000.

2. Regularized eigenvalues 100.99,1.

3. Ratio 100.99/1.


**Final answer:** κ falls from 10000 to 100.99.

**Interview / production takeaway:** Regularization trades estimation bias for better conditioning.


---


# Part 4 — Probability, statistics and model evaluation

Distributions, inference, sampling, uncertainty and evaluation.

<a id="p101"></a>

### Problem 101 — Weighted evaluation across segments

**Handbook formula entries:** 107.

**Question:** Three traffic segments have mean latencies 20,50,100 ms, request counts 100,30,20. Find unweighted and request-weighted mean.

**Formula / method:** Weighted mean=Σwᵢxᵢ/Σwᵢ.


**Detailed solution:**

1. Unweighted mean=(20+50+100)/3.

2. Weighted numerator=100×20+30×50+20×100=5500.

3. Total requests=150; weighted mean=5500/150.


**Final answer:** Unweighted 56.6666667 ms; weighted 36.6666667 ms.

**Interview / production takeaway:** Do not equally average segment means when segment sizes differ.


---

<a id="p102"></a>

### Problem 102 — Sample versus population spread

**Handbook formula entries:** 108,109.

**Question:** For data (1,4,7,10), find mean, population/sample variances and standard deviations.

**Formula / method:** Variance=Σ(x−mean)² divided by n or n−1; SD=sqrt.


**Detailed solution:**

1. Mean=22/4=5.5.

2. Deviations (−4.5,−1.5,1.5,4.5), squared sum=45.

3. Divide by 4 for population, 3 for sample, then square root.


**Final answer:** Population var 11.25, SD 3.354102; sample var 15, SD 3.8729833.

**Interview / production takeaway:** Choose denominator based on estimand; sample SD itself is not generally unbiased.


---

<a id="p103"></a>

### Problem 103 — Sample covariance and correlation

**Handbook formula entries:** 110,112.

**Question:** x=(2,4,6,8), y=(8,6,5,1). Compute sample covariance and Pearson correlation.

**Formula / method:** sxy=Σcentered products/(n−1); r=sxy/(sx sy).


**Detailed solution:**

1. Means x̄=5,ȳ=5. Deviations (−3,−1,1,3),(3,1,0,−4).

2. Cross-products sum −9−1+0−12=−22; sample covariance −22/3.

3. Squared deviations sum 20 and 26; denominator sqrt(20×26)/3.


**Final answer:** Cov=−22/3; r=-0.9647638.

**Interview / production takeaway:** Correlation is dimensionless and may be negative.


---

<a id="p104"></a>

### Problem 104 — Population covariance from a joint law

**Handbook formula entries:** 111.

**Question:** Random pair is (1,2) with probability .5, (3,6) with .25, (5,0) with .25. Compute covariance.

**Formula / method:** Cov=E[XY]−E[X]E[Y].


**Detailed solution:**

1. E[X]=.5+.75+1.25=2.5; E[Y]=1+1.5+0=2.5.

2. E[XY]=.5×2+.25×18+0=5.5.

3. Subtract 2.5×2.5=6.25.


**Final answer:** Cov=−.75.

**Interview / production takeaway:** Population expectation and sample covariance denominators are distinct.


---

<a id="p105"></a>

### Problem 105 — Standardization versus min–max

**Handbook formula entries:** 113.

**Question:** Training feature values 10,20,30,40. Use population SD to transform test value 50.

**Formula / method:** z=(x−μ)/σ; min–max=(x−min)/(max−min).


**Detailed solution:**

1. Training mean 25, variance=(225+25+25+225)/4=125.

2. z=(50−25)/√125.

3. Min–max=(50−10)/(40−10)=4/3.


**Final answer:** z=2.236068, min–max=1.3333333.

**Interview / production takeaway:** A test value can lie outside [0,1]; do not refit on test data.


---

<a id="p106"></a>

### Problem 106 — Discrete distribution normalization and CDF

**Handbook formula entries:** 114,115.

**Question:** P(X=0)=c, X=1:2c, X=2:3c. Find c and P(X≤1).

**Formula / method:** PMF sum=1; CDF sums masses up to threshold.


**Detailed solution:**

1. c+2c+3c=6c=1 ⇒ c=1/6.

2. P(0)=1/6,P(1)=1/3,P(2)=1/2.

3. CDF at 1 sums first two probabilities.


**Final answer:** c=1/6; F(1)=1/2.

**Interview / production takeaway:** CDF includes equality at discrete points.


---

<a id="p107"></a>

### Problem 107 — Continuous density normalization

**Handbook formula entries:** 114,115,116.

**Question:** p(x)=cx on 0≤x≤2, zero elsewhere. Find c, F(1), E[X].

**Formula / method:** Integral density=1; F(x)=∫p; E[X]=∫xp(x)dx.


**Detailed solution:**

1. ∫₀² cx dx=2c=1 ⇒ c=.5.

2. F(1)=.5×1²/2=.25.

3. E[X]=.5∫₀² x²dx=.5×8/3.


**Final answer:** c=.5, F(1)=.25, E[X]=4/3.

**Interview / production takeaway:** Density value is not probability at a point.


---

<a id="p108"></a>

### Problem 108 — Expectation, second moment and variance

**Handbook formula entries:** 116,118.

**Question:** X takes values 0,2,5 with probabilities .2,.5,.3. Compute mean, E[X²], variance.

**Formula / method:** E[X]=Σxp(x); Var=E[X²]−E[X]².


**Detailed solution:**

1. Mean=.2×0+.5×2+.3×5=2.5.

2. Second moment=.5×4+.3×25=9.5.

3. Subtract 2.5²=6.25.


**Final answer:** E=2.5, E[X²]=9.5, Var=3.25.

**Interview / production takeaway:** Expected value need not be a possible realization.


---

<a id="p109"></a>

### Problem 109 — Transform a noisy signal

**Handbook formula entries:** 117,118.

**Question:** E[X]=3, Var(X)=4. Y=−2X+7. Compute moments of Y.

**Formula / method:** E[aX+b]=aE[X]+b; Var(aX+b)=a²Var X.


**Detailed solution:**

1. Mean=−2×3+7=1.

2. Variance multiplier (−2)²=4.

3. Variance=4×4=16, SD=4.


**Final answer:** E[Y]=1, Var=16.

**Interview / production takeaway:** Constant shifts leave variance unchanged; negative scale squares.


---

<a id="p110"></a>

### Problem 110 — Variance of correlated activation blend

**Handbook formula entries:** 119,120.

**Question:** Var X=4, Var Y=16, Cov=3. Compute variance of 2X−.5Y via covariance matrix.

**Formula / method:** Var(wᵀX)=wᵀCw; include 2abCov.


**Detailed solution:**

1. C=[[4,3],[3,16]], w=(2,−.5).

2. Individual contributions 4×4=16 and .25×16=4.

3. Cross=2×2×(−.5)×3=−6.


**Final answer:** Variance=14; SD=3.7416574.

**Interview / production takeaway:** Neglecting covariance would yield 20, a wrong uncertainty estimate.


---

<a id="p111"></a>

### Problem 111 — Union and complement of system faults

**Handbook formula entries:** 121.

**Question:** CPU timeout probability .08, NPU error .05, both .02. Find either-fault and no-fault probabilities.

**Formula / method:** P(A∪B)=P(A)+P(B)−P(A∩B).


**Detailed solution:**

1. Union=.08+.05−.02=.11.

2. Complement=1−.11=.89.

3. Exactly one fault=.11−.02=.09.


**Final answer:** Either=.11, neither=.89, exactly one=.09.

**Interview / production takeaway:** Do not double-count requests with both faults.


---

<a id="p112"></a>

### Problem 112 — Conditional versus independent failures

**Handbook formula entries:** 122,123.

**Question:** P(A)=.10,P(B)=.20,P(A∩B)=.04. Find P(A given B) and test independence.

**Formula / method:** P(A given B)=P(A∩B)/P(B); independence requires product.


**Detailed solution:**

1. Conditional=.04/.20=.20.

2. Independence product=.10×.20=.02.

3. Observed joint .04≠.02.


**Final answer:** Conditional .20; not independent.

**Interview / production takeaway:** Knowing B doubles A's probability relative to marginal .10.


---

<a id="p113"></a>

### Problem 113 — Bayes for rare hallucination detection

**Handbook formula entries:** 124,125.

**Question:** Hallucinations occur in 2% of responses. Detector sensitivity .9, false-positive .08. Compute probability a flagged response hallucinated.

**Formula / method:** Posterior=likelihood×prior/total flag probability.


**Detailed solution:**

1. True flags=.02×.9=.018.

2. False flags=.98×.08=.0784; total .0964.

3. Divide .018/.0964.


**Final answer:** 18.6721992%.

**Interview / production takeaway:** A high-sensitivity detector can have low precision when errors are rare.


---

<a id="p114"></a>

### Problem 114 — Marginalizing joint probabilities

**Handbook formula entries:** 126.

**Question:** Joint table rows X=0,1; columns Y=0,1,2: [[.1,.2,.1],[.15,.25,.2]]. Compute marginals and P(Y=2 given X=1).

**Formula / method:** Sum joint probabilities along corresponding axes.


**Detailed solution:**

1. Row sums (.4,.6).

2. Column sums (.25,.45,.3).

3. Conditional=.2/.6.


**Final answer:** P(X)=(.4,.6), P(Y)=(.25,.45,.3), conditional 1/3.

**Interview / production takeaway:** Rows and columns must sum to one jointly, not separately.


---

<a id="p115"></a>

### Problem 115 — Law of total expectation and variance

**Handbook formula entries:** 127.

**Question:** Traffic segments A, B have probabilities .75,.25; latency means 20,60 ms; within-segment variances 16,100 ms². Compute global mean and variance.

**Formula / method:** E[X]=E[E[X given Y]]; Var=E[conditional Var]+Var(conditional mean).


**Detailed solution:**

1. Global mean=.75×20+.25×60=30.

2. Within=.75×16+.25×100=37.

3. Between=.75(20−30)²+.25(60−30)²=300.


**Final answer:** Mean 30 ms; variance 337 ms².

**Interview / production takeaway:** A global variance includes segment heterogeneity, not just average within-segment spread.


---

<a id="p116"></a>

### Problem 116 — Autoregressive joint sequence probability

**Handbook formula entries:** 128.

**Question:** A three-token sequence has conditional probabilities .8,.5,.1. Calculate joint probability and sum negative log-likelihood.

**Formula / method:** Joint product of conditionals; NLL=−Σln p.


**Detailed solution:**

1. Multiply .8×.5×.1=.04.

2. Log joint ln .04.

3. Negate to obtain NLL.


**Final answer:** Joint .04; NLL 3.2188758 nats.

**Interview / production takeaway:** Token probabilities are conditional, not assumed independent.


---

<a id="p117"></a>

### Problem 117 — Bernoulli request success

**Handbook formula entries:** 129.

**Question:** A request succeeds with probability .92. Define X=1 if success. Find expectation, variance and SD.

**Formula / method:** E[X]=p, Var=p(1−p).


**Detailed solution:**

1. Mean=.92.

2. Variance=.92×.08=.0736.

3. SD=√.0736.


**Final answer:** Mean .92; variance .0736; SD 0.2712932.

**Interview / production takeaway:** Bernoulli describes a single binary trial, not aggregated success count.


---

<a id="p118"></a>

### Problem 118 — Categorical next-token sampling

**Handbook formula entries:** 130.

**Question:** Token probabilities are (.4,.25,.2,.15), encoded as classes 0,1,2,3. Find event P(class≥2) and expected numeric class label.

**Formula / method:** Categorical event adds masses; E[label]=Σj pⱼ.


**Detailed solution:**

1. Event .2+.15=.35.

2. Expected label=0×.4+1×.25+2×.2+3×.15.

3. Sum .25+.4+.45=1.1.


**Final answer:** P=.35; E[label]=1.1.

**Interview / production takeaway:** Numeric labels are arbitrary; their average has no inherent semantic meaning.


---

<a id="p119"></a>

### Problem 119 — Binomial number of correct answers

**Handbook formula entries:** 131.

**Question:** Five independent tasks each succeed with p=.8. Compute exactly four successes, mean and variance.

**Formula / method:** P(K=k)=C(n,k)pᵏ(1−p)ⁿ⁻ᵏ.


**Detailed solution:**

1. C(5,4)=5; .8⁴=.4096, .2 failure.

2. Probability 5×.4096×.2=.4096.

3. E=5×.8=4; Var=5×.8×.2=.8.


**Final answer:** P(4)=.4096; mean 4; variance .8.

**Interview / production takeaway:** Binomial assumes independent trials with same p.


---

<a id="p120"></a>

### Problem 120 — Poisson incidents per hour

**Handbook formula entries:** 132.

**Question:** Average rate 3 incidents/hour under Poisson model. Find P(0), P(2), expected count and variance.

**Formula / method:** P(k)=e^(−λ)λᵏ/k!.


**Detailed solution:**

1. P(0)=e^(−3).

2. P(2)=e^(−3)×9/2.

3. Mean and variance both λ=3.


**Final answer:** P(0)=0.0497871, P(2)=0.2240418, E=Var=3.

**Interview / production takeaway:** A bursty correlated event process may not satisfy Poisson assumptions.


---

<a id="p121"></a>

### Problem 121 — Uniform distribution of injected delay

**Handbook formula entries:** 133.

**Question:** Additional test delay is uniform from 2 to 10 ms. Find mean, variance and P(delay>8).

**Formula / method:** E=(a+b)/2; Var=(b−a)²/12; probability=interval length/range.


**Detailed solution:**

1. Range 8 ms; mean 12/2=6.

2. Variance=64/12=16/3.

3. Tail interval (8,10] length two, probability 2/8.


**Final answer:** Mean 6 ms; variance 16/3 ms²; P=.25.

**Interview / production takeaway:** Uniform noise is a model assumption, not typical evidence for real latency.


---

<a id="p122"></a>

### Problem 122 — Exponential waiting time

**Handbook formula entries:** 134.

**Question:** Idle time until request is exponential with λ=4/s. Compute mean, variance and P(wait>.5s).

**Formula / method:** E=1/λ; Var=1/λ²; survival=e^(−λt).


**Detailed solution:**

1. Mean .25 s; variance 1/16=.0625 s².

2. Multiply rate by time: 4×.5=2.

3. Tail probability e^(−2).


**Final answer:** Mean .25 s; variance .0625 s²; tail 0.1353353.

**Interview / production takeaway:** Exponential waiting implies constant hazard; real traffic can be nonstationary.


---

<a id="p123"></a>

### Problem 123 — Normal density versus interval probability

**Handbook formula entries:** 135.

**Question:** X~N(100,15²). Compute density at x=100 and P(85≤X≤115).

**Formula / method:** Normal PDF at mean 1/(σ√2π); standardize interval.


**Detailed solution:**

1. Density at mean=1/(15√2π).

2. Endpoints z=(85−100)/15=−1, and +1.

3. Probability Φ(1)−Φ(−1).


**Final answer:** Density 0.0265962 per unit; interval probability 0.6826895.

**Interview / production takeaway:** PDF is a density; interval probability is dimensionless.


---

<a id="p124"></a>

### Problem 124 — Multivariate Gaussian anomaly score

**Handbook formula entries:** 136,137.

**Question:** Mean (1,2), covariance diag(4,9), observation (5,5). Compute Mahalanobis distance and two-dimensional Gaussian density.

**Formula / method:** d²=ΔᵀC⁻¹Δ; p=(2π)^−1(det C)^−1/2 exp(−d²/2).


**Detailed solution:**

1. Δ=(4,3), inverse diag(.25,1/9); d²=16/4+9/9=5.

2. det C=36, sqrt det=6.

3. Density=e^(−2.5)/(12π).


**Final answer:** Distance 2.236068; density 0.0021774.

**Interview / production takeaway:** Correlated covariance would require full quadratic form rather than separate scaling.


---

<a id="p125"></a>

### Problem 125 — Mahalanobis with correlated features

**Handbook formula entries:** 137.

**Question:** C=[[2,1],[1,2]], points x=(1,1), y=(0,0). Compare Euclidean and Mahalanobis distance.

**Formula / method:** C⁻¹=(1/3)[[2,−1],[−1,2]].


**Detailed solution:**

1. Δ=(1,1); inverse times Δ=(1/3,1/3).

2. Quadratic distance²=2/3.

3. Euclidean squared distance=2.


**Final answer:** Mahalanobis 0.8164966, Euclidean 1.4142136.

**Interview / production takeaway:** Mahalanobis discounts high-variance correlated directions.


---

<a id="p126"></a>

### Problem 126 — Bernoulli maximum likelihood

**Handbook formula entries:** 138.

**Question:** Out of 12 independent observations, 9 successes. Derive MLE p and evaluate log likelihood.

**Formula / method:** ℓ(p)=9ln p+3ln(1−p).


**Detailed solution:**

1. Set derivative 9/p−3/(1−p)=0 ⇒ 9(1−p)=3p.

2. p=.75; second derivative negative.

3. Insert estimate into log likelihood.


**Final answer:** p̂=.75, log likelihood -6.7480217.

**Interview / production takeaway:** Likelihood treats data as fixed; it is not itself a parameter distribution.


---

<a id="p127"></a>

### Problem 127 — Beta prior MAP estimate

**Handbook formula entries:** 139.

**Question:** A Bernoulli model sees 3 successes, 1 failure. Use Beta(2,3) prior. Compute MAP and MLE.

**Formula / method:** Posterior Beta(α+s,β+f); interior mode=(a−1)/(a+b−2).


**Detailed solution:**

1. Posterior parameters (5,4).

2. MAP=(5−1)/(5+4−2)=4/7.

3. MLE=3/4=.75.


**Final answer:** MAP 0.5714286, MLE .75.

**Interview / production takeaway:** MAP includes prior; posterior mean would instead be 5/9.


---

<a id="p128"></a>

### Problem 128 — Gaussian regression negative log likelihood

**Handbook formula entries:** 140.

**Question:** Residuals (2,−1,0), known σ=2. Compute joint NLL.

**Formula / method:** NLL=n ln(σ√2π)+SSE/(2σ²).


**Detailed solution:**

1. n=3, SSE=4+1+0=5.

2. Normalization term=3 ln(2√2π).

3. Residual term=5/8=.625.


**Final answer:** 5.4612571 nats.

**Interview / production takeaway:** If σ is fitted, its normalization term cannot be discarded.


---

<a id="p129"></a>

### Problem 129 — Central limit approximation for sample mean

**Handbook formula entries:** 141,142.

**Question:** Independent latency measurements have μ=50 ms, σ=12 ms; n=36. Approximate P(sample mean>54).

**Formula / method:** SE=σ/√n; CLT z=(x̄−μ)/SE.


**Detailed solution:**

1. SE=12/6=2 ms.

2. Threshold z=(54−50)/2=2.

3. Normal tail 1−Φ(2).


**Final answer:** SE 2 ms; probability 0.0227501.

**Interview / production takeaway:** CLT approximation can be poor in small samples or strongly dependent/heavy-tailed data.


---

<a id="p130"></a>

### Problem 130 — Student-t confidence interval

**Handbook formula entries:** 143.

**Question:** Sample n=16, x̄=80, s=12. Use two-sided 95% t critical 2.131 for df=15.

**Formula / method:** CI=x̄±t*s/√n.


**Detailed solution:**

1. SE=12/4=3.

2. Margin 2.131×3=6.393.

3. Subtract/add margin to mean.


**Final answer:** [73.607,86.393].

**Interview / production takeaway:** Interval coverage is a repeated-sampling property under assumptions.


---

<a id="p131"></a>

### Problem 131 — Two-sided hypothesis-test p-value

**Handbook formula entries:** 144.

**Question:** Null standardized statistic z=2.4. Compute two-sided p-value and decision at α=.05.

**Formula / method:** p=2(1−Φ(abs(z))).


**Detailed solution:**

1. Use absolute z=2.4.

2. Normal upper tail ≈.0081975.

3. Double tail≈.016395; compare .05.


**Final answer:** p=0.0163951; reject at .05.

**Interview / production takeaway:** P-value is not the probability the null hypothesis is true.


---

<a id="p132"></a>

### Problem 132 — Type II error and power

**Handbook formula entries:** 145.

**Question:** A one-sided normal z-test rejects Z>1.645. Under a specified alternative Z~N(2,1). Estimate α, β, power.

**Formula / method:** α=P₀(Z>threshold); β=P₁(Z≤threshold).


**Detailed solution:**

1. Under null α=1−Φ(1.645)≈.05.

2. Under alternative standardize threshold 1.645−2=−.355.

3. β=Φ(−.355); power=1−β.


**Final answer:** α=0.0499849, β=0.3612948, power=0.6387052.

**Interview / production takeaway:** Power depends on a specific alternative and test design.


---

<a id="p133"></a>

### Problem 133 — Bias–variance decomposition

**Handbook formula entries:** 146.

**Question:** True conditional mean=10. Across training sets predicted mean is 8, prediction variance=3, independent observation noise variance=2. Compute expected squared error.

**Formula / method:** MSE=variance of noise+bias²+prediction variance.


**Detailed solution:**

1. Bias=8−10=−2, squared=4.

2. Add estimator variance=3.

3. Add irreducible noise=2.


**Final answer:** Expected MSE=9.

**Interview / production takeaway:** Reducing bias can increase variance; evaluate total error.


---

<a id="p134"></a>

### Problem 134 — Paired evaluation uncertainty

**Handbook formula entries:** 142,116.

**Question:** Six per-prompt score improvements (percentage points) are 2,−1,3,0,4,−2. Compute mean, sample SD, SE and approximate 95% t CI using t=2.571.

**Formula / method:** Compute paired differences directly, then CI=mean±t*SE.


**Detailed solution:**

1. Mean=(2−1+3+0+4−2)/6=1.

2. Squared deviations 1,4,4,1,9,9 sum 28; s²=28/5=5.6.

3. SE=√5.6/√6; margin=2.571×SE.


**Final answer:** Mean 1 pp; SD 2.3664319 pp; CI [-1.483822,3.483822] pp.

**Interview / production takeaway:** Pairing exploits correlated outcomes on identical items; six observations provide weak evidence.


---

<a id="p135"></a>

### Problem 135 — Independent retry reliability

**Handbook formula entries:** 123,131.

**Question:** Three independent attempts each have failure probability .15. Compute probability at least one succeeds and expected attempts if stopping after first success or third attempt.

**Formula / method:** P(all fail)=p³; E[N]=1+P(first fails)+P(first two fail).


**Detailed solution:**

1. All failures=.15³=.003375.

2. At least one success=1−.003375.

3. Expected attempts=1+.15+.15².


**Final answer:** Success .996625; expected attempts 1.1725.

**Interview / production takeaway:** Independence may break during shared outages.


---

<a id="p136"></a>

### Problem 136 — Sample-size effect on uncertainty

**Handbook formula entries:** 141,142.

**Question:** Compare independent samples of n=25 and n=400 from a population with SD 30. Calculate SEM and reduction factor.

**Formula / method:** SEM=σ/√n; LLN motivates improving concentration.


**Detailed solution:**

1. For n=25, sqrt=5, SEM=6.

2. For n=400, sqrt=20, SEM=1.5.

3. Sample size grows 16×, standard error falls 4×.


**Final answer:** SEMs 6 and 1.5; 4× reduction.

**Interview / production takeaway:** More data does not correct sampling bias or guarantee individual outcomes become less variable.


---


# Part 5 — PCA, SVD and dimensionality reduction

Spectral compression and feature geometry.

<a id="p137"></a>

### Problem 137 — Center a multifeature dataset

**Handbook formula entries:** 147,148.

**Question:** Training rows (2,1),(4,5),(6,3). Calculate column means, centered data and sample covariance.

**Formula / method:** μ=Xᵀ1/n; Xc=X−1μᵀ; C=XcᵀXc/(n−1).


**Detailed solution:**

1. Means (4,3); centered rows (−2,−2),(0,2),(2,0).

2. Gram entries 8,4,4,8.

3. Divide by 2.


**Final answer:** C=[[4,2],[2,4]].

**Interview / production takeaway:** Center features by columns, not by each observation.


---

<a id="p138"></a>

### Problem 138 — Principal direction via Lagrange objective

**Handbook formula entries:** 149,150.

**Question:** Given covariance [[9,3],[3,9]], calculate variance along u=(1,0), along w=(1,1)/√2, and prove which is PC1.

**Formula / method:** Max wᵀCw under unit norm; Cw=λw.


**Detailed solution:**

1. Variance for u is 9.

2. C(1,1)=(12,12), so normalized w has variance 12.

3. Other normalized eigenvector (1,−1)/√2 has variance 6; 12 is maximum.


**Final answer:** PC1=(1,1)/√2, eigenvalue 12; PC2 eigenvalue 6.

**Interview / production takeaway:** The unit constraint prevents arbitrary scaling of projected variance.


---

<a id="p139"></a>

### Problem 139 — Choose a principal subspace

**Handbook formula entries:** 151,154,155.

**Question:** Eigenvalues 10,6,3,1. Select smallest number of PCs capturing at least 90% variance; compute captured trace.

**Formula / method:** Total captured variance tr(WᵀCW)=sum selected eigenvalues.


**Detailed solution:**

1. Total 20; top 1 captures 10/20=.5.

2. Top 2 captures 16/20=.8.

3. Top 3 captures 19/20=.95≥.9.


**Final answer:** k=3, captured trace 19, cumulative EVR 95%.

**Interview / production takeaway:** A variance threshold is an unsupervised compression heuristic, not a target-accuracy guarantee.


---

<a id="p140"></a>

### Problem 140 — PCA transform and approximate reconstruction

**Handbook formula entries:** 152,153.

**Question:** Training μ=(2,−1), retained unit axis w=(.6,.8). New observation x=(7,4). Compute score, reconstruction and residual.

**Formula / method:** z=(x−μ)·w; xhat=μ+zw.


**Detailed solution:**

1. Centered vector (5,5); score=3+4=7.

2. Reconstructed centered vector (4.2,5.6); add μ gives (6.2,4.6).

3. Residual=(.8,−.6), dot with w=.48−.48=0.


**Final answer:** z=7, xhat=(6.2,4.6), residual squared error 1.

**Interview / production takeaway:** Use training mean consistently for future observations and inverse transform.


---

<a id="p141"></a>

### Problem 141 — PCA via compact SVD

**Handbook formula entries:** 156.

**Question:** Centered dataset has n=51 and singular values 20,10,5. Determine covariance eigenvalues and first two EVRs.

**Formula / method:** λᵢ=sᵢ²/(n−1).


**Detailed solution:**

1. Divide squared singular values 400,100,25 by 50 ⇒ 8,2,.5.

2. Total variance=10.5.

3. First fraction 8/10.5; cumulative first two 10/10.5.


**Final answer:** λ=(8,2,.5); top1 76.1904762%, top2 95.2380952%.

**Interview / production takeaway:** Singular values themselves are not variances; square and divide.


---

<a id="p142"></a>

### Problem 142 — PCA compression error budget

**Handbook formula entries:** 157.

**Question:** Sample covariance eigenvalues 12,5,2,1 with n=101. Keep two axes. Find total squared reconstruction loss and mean squared error per feature (4 features).

**Formula / method:** Loss_F²=(n−1)Σdiscarded λ; per-entry MSE=loss/(nd).


**Detailed solution:**

1. Discarded variance 2+1=3.

2. Total residual energy=100×3=300.

3. Divide by 101×4=404.


**Final answer:** Frobenius squared error 300; per-entry MSE 0.7425743.

**Interview / production takeaway:** Per-row MSE and per-entry MSE have different denominators.


---

<a id="p143"></a>

### Problem 143 — Whiten PCA scores

**Handbook formula entries:** 158.

**Question:** A centered sample's first two PCA scores are (6,−3), eigenvalues 9,4. Compute whitened scores and resulting training covariance.

**Formula / method:** zwhite=z Λ⁻¹/².


**Detailed solution:**

1. Scale factors 1/√9=1/3 and 1/√4=1/2.

2. Apply to scores: (2,−1.5).

3. Training score covariance diag(9,4) transforms to diag(1,1).


**Final answer:** Whitened (2,−1.5); sample covariance I₂.

**Interview / production takeaway:** Tiny retained eigenvalues amplify noise; regularization or dropping them may be needed.


---

<a id="p144"></a>

### Problem 144 — Effect of feature standardization on PCA

**Handbook formula entries:** 148,154.

**Question:** Uncorrelated features have sample variances 100,1. Compare covariance PCA with correlation PCA.

**Formula / method:** Covariance C=diag(100,1); standardized C′=diag(1,1).


**Detailed solution:**

1. Original eigenvalues 100 and 1; first axis x captures 100/101.

2. Standardize with SD 10,1 to unit variances.

3. Two eigenvalues equal 1; any orthonormal axes are valid.


**Final answer:** Original top1 99.009901%; standardized top1 50%.

**Interview / production takeaway:** Standardization is a modeling choice; equal eigenvalues make directions nonunique.


---

<a id="p145"></a>

### Problem 145 — PCA loses a low-variance label feature

**Handbook formula entries:** 149,154.

**Question:** Features have diagonal covariance (400,.04); binary label equals sign of second coordinate, labels are balanced, and first coordinate is independent of second. What happens when retaining only top PC?

**Formula / method:** Top PC selects largest eigenvalue; EVR=400/400.04.


**Detailed solution:**

1. Largest variance is first axis, so w=(1,0).

2. Explained variance≈99.99%.

3. If labels are balanced, independent first coordinate carries no label signal; best classifier based on it alone is 50% accurate.


**Final answer:** EVR 99.990001%; best balanced population accuracy 50% under assumptions.

**Interview / production takeaway:** High variance retention can destroy task-relevant information.


---

<a id="p146"></a>

### Problem 146 — High-dimensional covariance rank limit

**Handbook formula entries:** 148,156.

**Question:** There are 40 observations and 768 features. After centering, maximum rank and minimum number of zero covariance eigenvalues?

**Formula / method:** rank(Xc)≤min(n−1,d), rank(C)=rank(Xc).


**Detailed solution:**

1. Centering forces centered rows to sum to zero.

2. At most 39 independent rows, so rank≤39.

3. Covariance has 768 eigenvalues, at least 768−39 zeros.


**Final answer:** Maximum rank 39; at least 729 zero eigenvalues.

**Interview / production takeaway:** Using thin SVD avoids forming the large covariance matrix unnecessarily.


---

<a id="p147"></a>

### Problem 147 — PCA with two axes in 3D

**Handbook formula entries:** 152,153.

**Question:** μ=(1,2,3), w₁=(1,0,0), w₂=(0,1/√2,1/√2), x=(5,6,9). Calculate scores, reconstruction and error.

**Formula / method:** Z=(x−μ)W; xhat=ZWᵀ+μ.


**Detailed solution:**

1. Centered x=(4,4,6), scores=(4,10/√2).

2. Reconstruct centered vector=(4,5,5), add μ=(5,7,8).

3. Residual=(0,−1,1); squared norm=2.


**Final answer:** Scores (4,5√2), reconstructed (5,7,8), squared error 2.

**Interview / production takeaway:** Projection uses orthonormal columns; direction signs may flip consistently.


---

<a id="p148"></a>

### Problem 148 — Embedding compression storage trade-off

**Handbook formula entries:** 154,155.

**Question:** Store 2 million embeddings, 1024 dims, FP32. PCA reduces to 128 dims stored FP16. Compute raw and compressed data bytes ignoring overhead; if EVR=.94, report both metrics.

**Formula / method:** Bytes=N×dimension×bytes/element; EVR is retained variance.


**Detailed solution:**

1. Raw=2,000,000×1024×4 bytes.

2. Compressed=2,000,000×128×2 bytes.

3. Ratio raw/compressed=16. PCA basis itself has 1024×128 coefficients, a separate overhead.


**Final answer:** 8.192 GB→0.512 GB (decimal), 16× data reduction; EVR 94%.

**Interview / production takeaway:** You must re-evaluate retrieval quality, index overhead, and projection compute.


---

<a id="p149"></a>

### Problem 149 — Exact rank from collinear centered data

**Handbook formula entries:** 156,157.

**Question:** Rows of Xc are (−3,−6),(0,0),(3,6). Compute C, top eigenvector and residual energy for rank 1.

**Formula / method:** C=XcᵀXc/(3−1).


**Detailed solution:**

1. Gram=[[18,36],[36,72]], covariance=[[9,18],[18,36]].

2. Trace 45, determinant 0; eigenvalues 45,0, axis (1,2)/√5.

3. Rank-one projection retains all centered data, so reconstruction residual zero.


**Final answer:** λ=(45,0); PC1=(1,2)/√5; residual energy 0.

**Interview / production takeaway:** Perfect collinearity creates a zero eigenvalue, not a negative one in exact arithmetic.


---

<a id="p150"></a>

### Problem 150 — Whitening near-degenerate variance

**Handbook formula entries:** 149,158.

**Question:** PCA eigenvalues 9 and .0001; original scores (3,.02). Compute whitening and amplification factor for weak direction.

**Formula / method:** Multiply by λ⁻¹/².


**Detailed solution:**

1. Large direction scale 1/3; whitened score 1.

2. Weak direction scale 100; whitened score 2.

3. A noise perturbation .001 on weak score becomes .1 after whitening.


**Final answer:** Whitened (1,2); weak-direction amplification 100×.

**Interview / production takeaway:** Whitening can magnify numerical noise and estimation errors.


---


# Part 6 — Neural networks, Transformers and information theory

Forward passes, backpropagation, attention and training losses.

<a id="p151"></a>

### Problem 151 — Affine layer followed by ReLU

**Handbook formula entries:** 159.

**Question:** W=[[2,−1],[1,3]], x=(2,4), b=(1,−2). Compute z and ReLU output.

**Formula / method:** z=Wx+b; a=max(0,z) elementwise.


**Detailed solution:**

1. Wx=(4−4,2+12)=(0,14).

2. Add bias giving (1,12).

3. Both values positive, so ReLU leaves them unchanged.


**Final answer:** z=(1,12), a=(1,12).

**Interview / production takeaway:** With column-vector convention W multiplies x on the left.


---

<a id="p152"></a>

### Problem 152 — Sigmoid probability and slope

**Handbook formula entries:** 160.

**Question:** At logit z=ln3, compute sigmoid and derivative.

**Formula / method:** σ(z)=1/(1+e^(−z)); σ′=σ(1−σ).


**Detailed solution:**

1. e^(−ln3)=1/3.

2. σ=1/(4/3)=3/4.

3. Slope=.75×.25=.1875.


**Final answer:** p=.75, slope .1875.

**Interview / production takeaway:** Sigmoid gradient is at most .25 and shrinks in saturation.


---

<a id="p153"></a>

### Problem 153 — Tanh output and derivative

**Handbook formula entries:** 161.

**Question:** Evaluate tanh at x=.5ln4 and derivative.

**Formula / method:** tanh x=(e^(2x)−1)/(e^(2x)+1); derivative=1−tanh².


**Detailed solution:**

1. 2x=ln4 ⇒ exp(2x)=4.

2. tanh=(4−1)/(4+1)=.6.

3. Derivative=1−.36=.64.


**Final answer:** Output .6, derivative .64.

**Interview / production takeaway:** Tanh is centered around zero, unlike sigmoid, but still saturates.


---

<a id="p154"></a>

### Problem 154 — ReLU backward masking

**Handbook formula entries:** 162.

**Question:** Pre-activation z=(−3,0,2,5), upstream gradient g=(4,7,−2,1). Use derivative convention 0 at zero. Find output and backward gradient.

**Formula / method:** ReLU=max(0,z); backward g*indicator(z>0).


**Detailed solution:**

1. Output replaces negatives by zero: (0,0,2,5).

2. Mask=(0,0,1,1).

3. Elementwise multiply upstream by mask.


**Final answer:** Activation (0,0,2,5), gradient (0,0,−2,1).

**Interview / production takeaway:** ReLU at zero is classically nondifferentiable; this is one framework convention.


---

<a id="p155"></a>

### Problem 155 — Exact and approximate GELU

**Handbook formula entries:** 163,164.

**Question:** At x=1, compute exact GELU, derivative and tanh approximation.

**Formula / method:** GELU=xΦ(x), g′=Φ(x)+xφ(x). Approximation .5x[1+tanh(√(2/π)(x+.044715x³))].


**Detailed solution:**

1. Φ(1)=.8413447, φ(1)=.2419707.

2. Exact output .8413447 and derivative 1.0833154.

3. Plug x=1 into tanh approximation and compare.


**Final answer:** Exact 0.8413447, derivative 1.0833155, approximation 0.841192.

**Interview / production takeaway:** GELU derivative may exceed one; approximate kernels need tolerance-based comparisons.


---

<a id="p156"></a>

### Problem 156 — SiLU activation and gradient

**Handbook formula entries:** 165.

**Question:** For x=ln2, compute SiLU and derivative via product rule.

**Formula / method:** SiLU=xσ(x), derivative=σ+xσ(1−σ).


**Detailed solution:**

1. σ(ln2)=2/3.

2. Output=(2/3)ln2.

3. Derivative=2/3+(2/9)ln2.


**Final answer:** Output 0.4620981, derivative 0.8206994.

**Interview / production takeaway:** SiLU is not simply sigmoid; it gates the original value.


---

<a id="p157"></a>

### Problem 157 — SwiGLU feed-forward computation

**Handbook formula entries:** 165.

**Question:** One token x=2, gate weight .5, up weight 3, down weight 2; no biases. Calculate scalar gated FFN.

**Formula / method:** Output=W_o[SiLU(W_g x)⊙W_u x].


**Detailed solution:**

1. Gate preactivation .5×2=1, SiLU(1)=1/(1+e⁻¹).

2. Up branch=3×2=6.

3. Multiply gate×up, then output weight 2.


**Final answer:** 8.7727029.

**Interview / production takeaway:** Gated FFNs have distinct gate and up projections, then an elementwise product.


---

<a id="p158"></a>

### Problem 158 — Stable softmax with large logits

**Handbook formula entries:** 166.

**Question:** Logits (1003,1001,1000). Compute normalized token probabilities without overflow.

**Formula / method:** Subtract max before exponentiating.


**Detailed solution:**

1. Maximum 1003; shifted values (0,−2,−3).

2. Exponentials (1,e⁻²,e⁻³); denominator 1+e⁻²+e⁻³.

3. Divide each exponential by denominator.


**Final answer:** (0.8437947, 0.1141952, 0.0420101).

**Interview / production takeaway:** Subtracting a common constant leaves softmax unchanged; all-masked rows need explicit handling.


---

<a id="p159"></a>

### Problem 159 — Stable log-sum-exp

**Handbook formula entries:** 167.

**Question:** Find LSE for logits (−1000,−1001,−1002).

**Formula / method:** LSE=m+ln Σ exp(z−m).


**Detailed solution:**

1. m=−1000; shifted (0,−1,−2).

2. Exp sum =1+e⁻¹+e⁻².

3. Take logarithm, then add m.


**Final answer:** -999.592394.

**Interview / production takeaway:** Direct exponentiation could underflow all terms to zero.


---

<a id="p160"></a>

### Problem 160 — Full softmax Jacobian for two classes

**Handbook formula entries:** 168.

**Question:** At probabilities p=(.7,.3), calculate J and verify common logit shifts do not change probabilities.

**Formula / method:** J=diag(p)−ppᵀ.


**Detailed solution:**

1. Diagonal values .7×.3=.21, .3×.7=.21.

2. Off-diagonal −.7×.3=−.21.

3. Multiply J by (1,1) to get (0,0).


**Final answer:** J=[[.21,−.21],[−.21,.21]].

**Interview / production takeaway:** Jacobian has a null direction because common logit translation is unidentifiable.


---

<a id="p161"></a>

### Problem 161 — Cross-entropy with label smoothing

**Handbook formula entries:** 169.

**Question:** Target distribution t=(.8,.1,.1), predicted q=(.6,.3,.1). Compute cross-entropy; compare one-hot class 1 loss.

**Formula / method:** H(t,q)=−Σtᵢln qᵢ.


**Detailed solution:**

1. Terms −.8ln .6,−.1ln .3,−.1ln .1.

2. Sum weighted log losses.

3. One-hot class 1 uses only −ln .6.


**Final answer:** Smoothed CE 0.7593163, one-hot 0.5108256.

**Interview / production takeaway:** With soft targets every class with positive target mass contributes.


---

<a id="p162"></a>

### Problem 162 — Cross-entropy logit gradient and curvature

**Handbook formula entries:** 170.

**Question:** q=(.5,.3,.2), one-hot target class 2 (second coordinate). Find gradient and Hessian.

**Formula / method:** g=q−t; H=diag(q)−qqᵀ.


**Detailed solution:**

1. g=(.5,−.7,.2); sum zero.

2. Diagonals .25,.21,.16; cross entries −.15,−.10,−.06.

3. Use symmetry to complete matrix; each row sum zero.


**Final answer:** g=(.5,−.7,.2); H=((0.25, -0.15, -0.1), (-0.15, 0.21, -0.06), (-0.1, -0.06, 0.16)).

**Interview / production takeaway:** The shortcut p−y assumes normalized target probabilities and softmax-CE.


---

<a id="p163"></a>

### Problem 163 — Binary classification loss and gradient

**Handbook formula entries:** 171.

**Question:** Logit z=ln4, label y=0. Compute probability, BCE and gradient w.r.t. logit.

**Formula / method:** p=σ(z), BCE=−y ln p−(1−y)ln(1−p), derivative p−y.


**Detailed solution:**

1. p=4/5=.8.

2. For y=0, loss=−ln(.2).

3. Gradient=.8−0=.8; positive sign pushes logit downward.


**Final answer:** BCE 1.6094379, gradient .8.

**Interview / production takeaway:** A confidently wrong example has a substantial loss and corrective gradient.


---

<a id="p164"></a>

### Problem 164 — Stable BCE extreme logit

**Handbook formula entries:** 172.

**Question:** For z=−120 and label y=1, compute stable binary cross-entropy.

**Formula / method:** Stable BCE=max(z,0)−zy+ln(1+e^(−abs(z))).


**Detailed solution:**

1. max(−120,0)=0.

2. −zy=120.

3. Residual ln(1+exp(−120)) is about 7.67×10⁻⁵³, negligible at normal floating precision.


**Final answer:** Loss ≈120 nats.

**Interview / production takeaway:** Direct −ln(sigmoid(−120)) can overflow or underflow depending on format.


---

<a id="p165"></a>

### Problem 165 — Backpropagate a two-layer scalar network

**Handbook formula entries:** 173,174.

**Question:** Input x=2; w₁=.5,b₁=0; hidden ReLU; w₂=3,b₂=1; target y=2; half squared loss. Find both weight/bias gradients.

**Formula / method:** δout=ŷ−y, δhidden=w₂δout·ReLU′; ∇w=δ·previous activation.


**Detailed solution:**

1. z₁=1, a₁=1; ŷ=3×1+1=4; L=.5(4−2)²=2.

2. δ₂=2; dw₂=2×1=2, db₂=2.

3. δ₁=3×2×1=6; dw₁=6×2=12, db₁=6.


**Final answer:** dw₁=12, db₁=6, dw₂=2, db₂=2.

**Interview / production takeaway:** Backprop computes gradients; optimizer decides how to update.


---

<a id="p166"></a>

### Problem 166 — LayerNorm with affine parameters

**Handbook formula entries:** 175.

**Question:** Normalize x=(1,3,5), γ=(1,2,1), β=(0,1,−1), ε≈0. Find output.

**Formula / method:** μ=mean x, v=mean squared deviations; y=γ*(x−μ)/sqrt(v)+β.


**Detailed solution:**

1. μ=3, population v=(4+0+4)/3=8/3.

2. Normalized values (−2/√(8/3),0,2/√(8/3)).

3. Multiply by γ and add β.


**Final answer:** (-1.2247449, 1, 0.2247449).

**Interview / production takeaway:** LayerNorm uses per-token feature mean/variance, not sample variance with d−1.


---

<a id="p167"></a>

### Problem 167 — RMSNorm versus LayerNorm

**Handbook formula entries:** 176.

**Question:** For x=(2,4), γ=(1,1), ε≈0, compute RMSNorm and zero-affine LayerNorm.

**Formula / method:** RMS=sqrt(mean x²); LayerNorm subtracts mean first.


**Detailed solution:**

1. RMS=√((4+16)/2)=√10.

2. RMSNorm=(2,4)/√10.

3. For LayerNorm, mean 3 and variance 1 give (−1,1).


**Final answer:** RMSNorm (0.6324555, 1.2649111), LayerNorm=(−1,1).

**Interview / production takeaway:** RMSNorm does not remove the mean.


---

<a id="p168"></a>

### Problem 168 — Residual Jacobian and gradient

**Handbook formula entries:** 177.

**Question:** F(x)=Ax, A=[[.2,.1],[−.3,.4]]. For upstream gradient (2,1), find residual block input gradient.

**Formula / method:** y=x+F(x), J=I+A; g_x=Jᵀg_y.


**Detailed solution:**

1. J=[[1.2,.1],[−.3,1.4]].

2. Transpose and multiply: first 1.2×2−.3×1=2.1.

3. Second .1×2+1.4×1=1.6.


**Final answer:** Input gradient (2.1,1.6).

**Interview / production takeaway:** Residual adds identity path but gradients are not always exactly unchanged.


---

<a id="p169"></a>

### Problem 169 — QKV projection by hand

**Handbook formula entries:** 178.

**Question:** Two tokens X=[[1,2],[3,1]], W_Q=I, W_K=[[0,1],[1,0]], W_V=diag(2,3). Compute Q,K,V.

**Formula / method:** Q=XW_Q; K=XW_K; V=XW_V.


**Detailed solution:**

1. Q=X unchanged.

2. K swaps columns to [[2,1],[1,3]].

3. V scales columns: [[2,6],[6,3]].


**Final answer:** Q=[[1,2],[3,1]]; K=[[2,1],[1,3]]; V=[[2,6],[6,3]].

**Interview / production takeaway:** Query/key/value weights are separately learned projections in typical attention.


---

<a id="p170"></a>

### Problem 170 — Causal attention over two tokens

**Handbook formula entries:** 179.

**Question:** Q=K=I₂, V=[[3,1],[1,5]], dk=2. Find masked self-attention output.

**Formula / method:** Scores=QKᵀ/√2; row-wise softmax after causal mask.


**Detailed solution:**

1. Unmasked scores diag(1/√2,1/√2), off-diagonal 0. Mask first row's second key.

2. First row weights (1,0); second row weights (1/(1+e^(1/√2)),e^(1/√2)/(1+e^(1/√2))).

3. Multiply each weighted row by V.


**Final answer:** First (3,1), second (1.6604769, 3.6790462).

**Interview / production takeaway:** Mask before softmax; a future key must contribute zero.


---

<a id="p171"></a>

### Problem 171 — Multi-head output projection

**Handbook formula entries:** 180.

**Question:** Two scalar heads have outputs 2 and −1; W_O=[[1,3],[2,−2]] in row convention. Compute output vector.

**Formula / method:** Concat(head₁,head₂)W_O.


**Detailed solution:**

1. Concatenate to row (2,−1).

2. First output=2×1+(−1)×2=0.

3. Second=2×3+(−1)×(−2)=8.


**Final answer:** (0,8).

**Interview / production takeaway:** Concatenation is not averaging heads; output projection mixes their channels.


---

<a id="p172"></a>

### Problem 172 — Pre-norm versus post-norm attention block

**Handbook formula entries:** 181.

**Question:** Input x=(2,6); attention sublayer maps u→.5u, LN has γ=1,β=0, ε≈0. Compute first residual block for pre- and post-norm (omit FFN).

**Formula / method:** Pre=x+Attn(LN(x)); post=LN(x+Attn(x)).


**Detailed solution:**

1. LN(x)=(−1,1), so pre update=(−.5,.5).

2. Pre result=(1.5,6.5).

3. Post residual 1.5x=(3,9), normalize to (−1,1).


**Final answer:** Pre=(1.5,6.5), post=(−1,1).

**Interview / production takeaway:** Changing norm placement changes architecture; checkpoints are not interchangeable just by reordering.


---

<a id="p173"></a>

### Problem 173 — Two-layer FFN

**Handbook formula entries:** 182.

**Question:** x=(1,−2), W₁=[[2,1],[−1,2],[1,−1]], b₁=(1,0,−1), activation ReLU, W₂=[[1,2,−1],[0,1,3]], b₂=(0,1). Compute output.

**Formula / method:** FFN=W₂ReLU(W₁x+b₁)+b₂.


**Detailed solution:**

1. First preact: (2−2+1,−1−4,1+2−1)=(1,−5,2).

2. ReLU gives (1,0,2).

3. Second layer: (1−2,0+0+6+1)=(−1,7).


**Final answer:** Output (−1,7).

**Interview / production takeaway:** FFN is typically positionwise; its activation and intermediate dimension affect compute.


---

<a id="p174"></a>

### Problem 174 — RoPE relative-angle identity

**Handbook formula entries:** 183.

**Question:** q=(1,0), k=(1,0), rotary angle per position π/6. Rotate query at m=1 and key at n=3, compute dot product.

**Formula / method:** (R_mq)ᵀ(R_nk)=qᵀR_(n−m)k.


**Detailed solution:**

1. Query rotation π/6 gives (√3/2,.5).

2. Key rotation π/2 gives (0,1).

3. Dot=.5, matching cos((3−1)π/6)=cos(π/3).


**Final answer:** Dot product .5, both norms 1.

**Interview / production takeaway:** Relative-position identity holds for the rotation components; it does not guarantee long-context extrapolation.


---

<a id="p175"></a>

### Problem 175 — Sequence perplexity with masked tokens

**Handbook formula entries:** 184.

**Question:** Five correct-token probabilities (.9,.5,.25,.4,.8); masks (0,1,1,0,1). Compute NLL and PPL over scored tokens only.

**Formula / method:** NLL=−Σscored ln p; PPL=exp(NLL/count).


**Detailed solution:**

1. Scored values .5,.25,.8; product .1.

2. NLL=−ln .1=ln10; count=3.

3. PPL=10^(1/3).


**Final answer:** NLL 2.3025851, mean 0.7675284, PPL 2.1544347.

**Interview / production takeaway:** Always report the tokenization and scoring mask when comparing perplexity.


---

<a id="p176"></a>

### Problem 176 — Entropy, forward KL and reverse KL

**Handbook formula entries:** 185.

**Question:** P=(.6,.4), Q=(.9,.1). Compute H(P), H(P,Q), KL(P‖Q), KL(Q‖P).

**Formula / method:** H(P)=−Σp ln p; KL(P‖Q)=Σp ln(p/q).


**Detailed solution:**

1. H(P)=−.6ln .6−.4ln .4.

2. Cross entropy=−.6ln .9−.4ln .1; subtract H(P).

3. Reverse KL=.9ln(.9/.6)+.1ln(.1/.4).


**Final answer:** H 0.6730117, CE 0.9842503, forward 0.3112387, reverse 0.2262892 nats.

**Interview / production takeaway:** KL is asymmetric; zero predicted mass on positive target support gives infinite forward KL.


---

<a id="p177"></a>

### Problem 177 — Mutual information from binary joint distribution

**Handbook formula entries:** 186.

**Question:** P(X,Y)=[[.4,.1],[.1,.4]]. Compute I(X;Y).

**Formula / method:** I=Σp(x,y)ln[p(x,y)/(p(x)p(y))].


**Detailed solution:**

1. Each marginal=(.5,.5); independent joint baseline .25 for each cell.

2. Diagonal contributions 2×.4 ln(.4/.25).

3. Off-diagonal contributions 2×.1 ln(.1/.25).


**Final answer:** 0.1927448 nats.

**Interview / production takeaway:** Mutual information detects dependence beyond ordinary linear association.


---

<a id="p178"></a>

### Problem 178 — Temperature effect on token probabilities

**Handbook formula entries:** 187.

**Question:** Logits (2,0). Calculate first-token probability at T=.5,1,2.

**Formula / method:** Softmax of logits/T; first p=1/(1+exp(−2/T)).


**Detailed solution:**

1. At T=.5, gap=4, p=1/(1+e⁻⁴).

2. At T=1, gap=2.

3. At T=2, gap=1; distribution less concentrated.


**Final answer:** (0.9820138, 0.8807971, 0.7310586).

**Interview / production takeaway:** Positive temperature changes confidence, not argmax ranking.


---

<a id="p179"></a>

### Problem 179 — InfoNCE with one positive and two negatives

**Handbook formula entries:** 188.

**Question:** Similarity scores (.8,.3,.1); first is positive, τ=.2. Calculate contrastive loss.

**Formula / method:** L=−ln(exp(s+/τ)/Σexp(sj/τ)).


**Detailed solution:**

1. Scale scores by τ: (4,1.5,.5).

2. Shift max to zero: (0,−2.5,−3.5).

3. Loss=ln(1+e⁻²·⁵+e⁻³·⁵).


**Final answer:** 0.1064141.

**Interview / production takeaway:** Denominator must include the positive key and all chosen negatives.


---

<a id="p180"></a>

### Problem 180 — Temperature distillation objective

**Handbook formula entries:** 189.

**Question:** Teacher distribution at T=2 is (.7,.3); student (.5,.5). Supervised loss=.8, α=.25. Find total distillation loss.

**Formula / method:** L=αLsup+(1−α)T²KL(teacher‖student).


**Detailed solution:**

1. KL=.7ln(1.4)+.3ln(.6).

2. Distillation weight (1−.25)×4=3.

3. Supervised contribution .25×.8=.2; add 3KL.


**Final answer:** KL 0.0822829, total 0.4468486.

**Interview / production takeaway:** Teacher and student distributions must be evaluated at the same temperature.


---


# Part 7 — Post-training, precision and production AI systems

Preference objectives, quantization, memory, latency and speculative decoding.

<a id="p181"></a>

### Problem 181 — Direct preference optimization loss

**Handbook formula entries:** 190.

**Question:** Policy gives preferred/rejected sequence probabilities .3,.1; reference gives .2,.2 on same prompt. β=.5. Compute one-pair DPO loss.

**Formula / method:** DPO=−ln σ(β[ln(πw/refw)−ln(πl/refl)]).


**Detailed solution:**

1. Relative preferred ratio=.3/.2=1.5; rejected=.1/.2=.5.

2. Difference of log ratios=ln(1.5/.5)=ln3.

3. Scaled logit=.5ln3; loss=ln(1+exp(−.5ln3)).


**Final answer:** DPO loss 0.4557464 nats.

**Interview / production takeaway:** Use whole completion conditional log probabilities with consistent masking; these are synthetic illustrative probabilities.


---

<a id="p182"></a>

### Problem 182 — KL-regularized reward objective

**Handbook formula entries:** 190.

**Question:** A policy chooses responses A,B with probabilities .8,.2 and rewards 3,1; reference probabilities .5,.5; β=.4. Compute reward minus KL cost.

**Formula / method:** J=Eπ[r]−βKL(π‖πref).


**Detailed solution:**

1. Expected reward=.8×3+.2×1=2.6.

2. KL=.8ln(1.6)+.2ln(.4).

3. Subtract .4 times KL from reward.


**Final answer:** Reward 2.6; KL 0.1927448, J 2.5229021.

**Interview / production takeaway:** KL regularization balances reward with policy drift; direction of KL matters.


---

<a id="p183"></a>

### Problem 183 — Safety-classifier confusion matrix

**Handbook formula entries:** 191.

**Question:** TP=45, FP=15, TN=925, FN=15. Calculate accuracy, precision, recall and F1.

**Formula / method:** P=TP/(TP+FP), R=TP/(TP+FN), F1=2PR/(P+R).


**Detailed solution:**

1. Total 1000, correct=45+925=970.

2. P=45/60=.75; R=45/60=.75.

3. Harmonic mean=.75; an always-negative classifier would have 940/1000=.94 accuracy.


**Final answer:** Accuracy 97%; precision, recall, F1 each 75%.

**Interview / production takeaway:** Accuracy can conceal rare-event errors.


---

<a id="p184"></a>

### Problem 184 — Calibration Brier score

**Handbook formula entries:** 192.

**Question:** Four binary predictions p=(.9,.8,.2,.1), outcomes y=(1,0,1,0). Compute Brier score.

**Formula / method:** Brier=mean((p−y)²).


**Detailed solution:**

1. Errors (−.1,.8,−.8,.1).

2. Squares .01,.64,.64,.01; sum 1.30.

3. Divide by four.


**Final answer:** Brier=.325.

**Interview / production takeaway:** A model can have good threshold accuracy but poor probability calibration; Brier is a proper score, not a pure calibration measure.


---

<a id="p185"></a>

### Problem 185 — Welford streaming variance

**Handbook formula entries:** 193.

**Question:** Stream x=(10,14,12). Start mean=0,M2=0; compute each state and final sample variance.

**Formula / method:** δ=x−μold; μnew=μold+δ/n; M2new=M2old+δ(x−μnew).


**Detailed solution:**

1. n=1: δ=10, μ=10, M2=0.

2. n=2: δ=4, μ=12, M2=0+4×2=8.

3. n=3: δ=0, μ=12, M2=8; divide by n−1=2.


**Final answer:** Mean 12, sample variance 4, population variance 8/3.

**Interview / production takeaway:** Maintain Welford states rather than subtracting huge raw second moments.


---

<a id="p186"></a>

### Problem 186 — Floating-point spacing at one

**Handbook formula entries:** 194.

**Question:** FP32 has 23 fraction bits, FP16 10, BF16 7. Calculate spacing above 1 and compare representable 1+2⁻⁹.

**Formula / method:** Machine epsilon=2⁻ᶠ (spacing from 1 to next normal floating number).


**Detailed solution:**

1. FP32 spacing=2⁻²³; FP16=2⁻¹⁰; BF16=2⁻⁷.

2. Increment 2⁻⁹≈.001953125 is two FP16 ulps at 1 and many FP32 ulps.

3. BF16 ulp=.0078125; increment less than half ulp, rounds to 1 under nearest rounding.


**Final answer:** FP32 1.192093e-07, FP16 0.0009766, BF16 0.0078125; BF16 rounds 1+2⁻⁹ to 1.

**Interview / production takeaway:** BF16 range is broad but fraction precision is lower than FP16.


---

<a id="p187"></a>

### Problem 187 — Affine quantization with zero-point

**Handbook formula entries:** 195,196.

**Question:** Unsigned 8-bit quantization scale .2, zero-point 100. Quantize x=(−.34,1.19,40) using nearest rounding, clip to [0,255], then dequantize.

**Formula / method:** q=clip(round(x/s)+z); xhat=s(q−z).


**Detailed solution:**

1. Divide by .2: (−1.7,5.95,200); round (−2,6,200).

2. Add 100 ⇒ (98,106,300); clip final entry to 255.

3. Dequantize .2×(−2,6,155)=(−.4,1.2,31).


**Final answer:** q=(98,106,255), reconstructed (−.4,1.2,31), abs errors (.06,.01,9).

**Interview / production takeaway:** Half-step error bound .1 holds for nonsaturated values only.


---

<a id="p188"></a>

### Problem 188 — Uniform rounding noise approximation

**Handbook formula entries:** 196.

**Question:** Assume nonsaturating nearest rounding, quantization scale .04, uniformly distributed rounding errors over [−s/2,s/2]. Compute max error, variance, RMS and expected SSE for 6000 independent weights.

**Formula / method:** Max=s/2; Var=s²/12; RMS=s/√12; expected SSE=N Var if mean zero.


**Detailed solution:**

1. Max=.02.

2. Variance=.0016/12; standard deviation square root.

3. Expected squared error sum=6000×.0016/12=.8.


**Final answer:** Max .02; var 0.0001333, RMS 0.011547, expected SSE .8.

**Interview / production takeaway:** Uniform error is an approximation, not guaranteed for trained weights or clipping.


---

<a id="p189"></a>

### Problem 189 — Online softmax block update

**Handbook formula entries:** 197.

**Question:** Scalar values with block 1 scores (0,ln2), values (2,4); block 2 score ln4, value 8. Use running max m, denominator l and numerator u.

**Formula / method:** m′=max(m,block max), l′=exp(m−m′)l+Σexp(s−m′), u′=same scaling of old u+weighted values.


**Detailed solution:**

1. First block m=ln2; scaled weights (.5,1), l=1.5,u=.5×2+4=5.

2. New max ln4; old rescale exp(ln2−ln4)=.5. Add new scaled weight 1.

3. l′=.75+1=1.75; u′=2.5+8=10.5; output=u′/l′.


**Final answer:** O=6; full weighted calculation (2+8+32)/(1+2+4)=6.

**Interview / production takeaway:** Online update is mathematically exact but floating-point reduction orders can differ.


---

<a id="p190"></a>

### Problem 190 — Transformer GEMM and attention FLOPs

**Handbook formula entries:** 198.

**Question:** Single batch with 256 tokens, hidden 768, output width 3072. Also compute attention score/value FLOPs per head for t_q=t_k=256, dk=dv=64.

**Formula / method:** GEMM≈2mnp; attention head≈2t_qt_k(dk+dv).


**Detailed solution:**

1. GEMM=2×256×768×3072.

2. Attention score=2×256²×64; value same.

3. Sum two attention operations.


**Final answer:** GEMM 1,207,959,552 FLOPs; attention/head 16,777,216 FLOPs.

**Interview / production takeaway:** These count multiply and add separately and omit activations, masks, projection and softmax overhead where applicable.


---

<a id="p191"></a>

### Problem 191 — KV-cache memory for concurrent requests

**Handbook formula entries:** 199.

**Question:** Decoder L=24,hkv=8,head dim=128,B=6,T=2048, BF16 elements 2 bytes. Compute cache bytes and MiB.

**Formula / method:** M=2BTLhkv dh b.


**Detailed solution:**

1. Per token per sequence=2×24×8×128×2=98,304 bytes (96 KiB).

2. Total cached tokens=6×2048=12,288.

3. Multiply and convert bytes to MiB by /2²⁰.


**Final answer:** 1,207,959,552 bytes = 1,152 MiB.

**Interview / production takeaway:** Real serving memory includes weights, temporary activations, paging, metadata and fragmentation.


---

<a id="p192"></a>

### Problem 192 — Roofline arithmetic intensity

**Handbook formula entries:** 200.

**Question:** CPU/NPU kernel performs 4 billion FLOPs moving 500 million bytes; hardware peak 8 TFLOP/s, bandwidth 80 GB/s. Estimate ideal bound and minimum kernel time.

**Formula / method:** I=FLOPs/bytes; throughput≤min(peak,BW×I).


**Detailed solution:**

1. I=4e9/5e8=8 FLOP/byte.

2. Bandwidth bound 80 GB/s×8=.64 TFLOP/s, lower than 8.

3. Ideal time lower bound=4e9/.64e12=.00625 s.


**Final answer:** I=8, throughput≤0.64 TFLOP/s, time≥6.25 ms.

**Interview / production takeaway:** Roofline is a bound, not a measured latency.


---

<a id="p193"></a>

### Problem 193 — Amdahl's law with transfer overhead

**Handbook formula entries:** 200.

**Question:** Baseline end-to-end latency 100 ms; 75% accelerated by 5×, remaining unchanged, new CPU/NPU transfer overhead 12 ms. Compute speedup with/without overhead.

**Formula / method:** Ideal speedup=1/((1−f)+f/s); add transfer time in actual model.


**Detailed solution:**

1. Unaffected latency=25 ms; accelerated segment=75/5=15 ms.

2. Ideal total 40 ms, speedup 2.5×.

3. New actual model total=40+12=52 ms.


**Final answer:** Ideal 2.5×; including overhead 1.9230769×, modeled latency 52 ms.

**Interview / production takeaway:** Device partitioning must be justified by end-to-end performance, including synchronization.


---

<a id="p194"></a>

### Problem 194 — LoRA adapter parameter budget

**Handbook formula entries:** 201.

**Question:** Apply rank-32 adapters to Q and V projections, each 3072×3072, for 28 layers. Count trainable weights and BF16 adapter storage (excluding other state).

**Formula / method:** Per adapter r(din+dout); bytes=count×2.


**Detailed solution:**

1. Each adapter=32×6144=196608 parameters.

2. Number of adapters=2×28=56.

3. Multiply parameter count and two-byte storage.


**Final answer:** 11,010,048 parameters; 21 MiB BF16 adapter weights.

**Interview / production takeaway:** Training also requires gradients, optimizer states and activations; adapter storage is not total training memory.


---

<a id="p195"></a>

### Problem 195 — Integer accumulation worst-case range

**Handbook formula entries:** 195,198.

**Question:** Symmetric int8 operands each bounded by magnitude 127. For inner dimension 8192, find bound on dot product and largest dimension guaranteed safe in signed int32 without bias.

**Formula / method:** Worst-case n×127²; int32 positive limit 2³¹−1.


**Detailed solution:**

1. Single product max 16129.

2. Dot bound=8192×16129.

3. Divide int32 limit by 16129 and take floor.


**Final answer:** Bound 132,128,768; maximum safe n=133,144 under given assumptions.

**Interview / production takeaway:** Zero-points, bias, partial sums and saturation semantics may change exact hardware bounds.


---

<a id="p196"></a>

### Problem 196 — Paged KV-cache fragmentation

**Handbook formula entries:** 199.

**Question:** Cache uses 16-token blocks. Three requests of lengths 17,31,33 tokens, allocate whole blocks. Per-token KV storage is 64 KiB. Compute reserved, live, wasted bytes and utilization.

**Formula / method:** Blocks/request=ceil(T/16); reserved tokens=16×Σblocks.


**Detailed solution:**

1. Blocks 2,2,3 ⇒ allocated 112 tokens.

2. Live 17+31+33=81, wasted 31.

3. Multiply by 64 KiB and divide live by allocated.


**Final answer:** Reserved 7 MiB; live 5.0625 MiB; waste 1.9375 MiB; utilization 72.3214286%.

**Interview / production takeaway:** Paging limits fragmentation; variable-length sequences still incur partially empty blocks.


---

<a id="p197"></a>

### Problem 197 — Model weight bandwidth bound

**Handbook formula entries:** 198,199,200.

**Question:** A 7-billion-parameter dense model stores all weights in ideal 4-bit packing with no metadata. Measured sustainable bandwidth 70 GB/s; assume each single-batch decode step streams every weight once and no other traffic. Find theoretical token/s limit.

**Formula / method:** Weight bytes=P×bits/8; ideal step time≥bytes/BW.


**Detailed solution:**

1. Bytes=7e9×.5=3.5e9=3.5 GB.

2. Transfer time≥3.5/70=.05 s per token.

3. Invert seconds/token to get ceiling.


**Final answer:** Ideal ≤20 tokens/s under stated assumptions.

**Interview / production takeaway:** Actual speed may be lower due to scales, KV reads, compute, transfers and overhead; reuse/caching can change the assumed traffic.


---

<a id="p198"></a>

### Problem 198 — Top-p sampling after sorting

**Handbook formula entries:** 187,130.

**Question:** Token distribution sorted (.45,.25,.15,.10,.05); nucleus threshold .8. Keep the smallest prefix with cumulative mass≥.8; renormalize.

**Formula / method:** Find cumulative mass, include threshold-crossing token, divide retained p by retained mass.


**Detailed solution:**

1. Cumulative .45,.70,.85; third token included.

2. Retained mass .85, discard final two.

3. Divide .45,.25,.15 by .85.


**Final answer:** Three-token distribution (0.5294118, 0.2941176, 0.1764706).

**Interview / production takeaway:** Threshold crossing requires including the token that first reaches/exceeds p; implementation conventions may differ on ties.


---

<a id="p199"></a>

### Problem 199 — Speculative decoding acceptance correction

**Handbook formula entries:** 128,130.

**Question:** Target p=(.6,.3,.1), draft q=(.4,.4,.2). Compute token-level acceptance probabilities min(1,pᵢ/qᵢ), total acceptance rate and residual distribution if rejected.

**Formula / method:** Accept proposal i with min(1,pᵢ/qᵢ); residual ∝max(p−q,0).


**Detailed solution:**

1. Ratios 1.5,.75,.5 ⇒ accept probabilities (1,.75,.5).

2. Total acceptance=.4×1+.4×.75+.2×.5=.8.

3. Residual positive difference=(.2,0,0); normalize by .2 ⇒ (1,0,0).


**Final answer:** Acceptance rate .8; residual=(1,0,0).

**Interview / production takeaway:** Correct residual sampling preserves target distribution at this single step, not arbitrary biased acceptance.


---

<a id="p200"></a>

### Problem 200 — End-to-end serving capacity planning

**Handbook formula entries:** 198–200.

**Question:** A scheduler has 12 GiB available for KV cache; each token cache is 128 KiB. Sequences have up to 4096 tokens each in dense reservation. Model prefill TTFT=180 ms and decode inter-token latency 25 ms; response length 100 tokens including first. Compute max fully reserved sequences and latency for one response.

**Formula / method:** Capacity=floor(cache bytes/(per-sequence bytes)); total≈TTFT+(N−1)×ITL.


**Detailed solution:**

1. Sequence cache=4096×128 KiB=512 MiB; 12 GiB=12288 MiB.

2. Maximum fully reserved sequences=12288/512=24, ignoring overhead.

3. 100 tokens includes first at 180 ms, leaving 99 intervals of 25 ms: 180+2475.


**Final answer:** 24 ideal reservations; response latency 2655 ms=2.655 s.

**Interview / production takeaway:** Do not assume all 24 sequences meet single-request latency simultaneously; throughput/latency and scheduling must be measured.


---


# Formula-to-problem index

All 201 numbered formula entries from the original handbook are represented. Problem references are listed below so you can deliberately revisit a weak formula.

| Formula number | Formula name | Problems |
|---:|---|---|
| 1 | L1 norm | [001](#p001) |
| 2 | L2 norm | [001](#p001) |
| 3 | Squared Euclidean norm | [001](#p001) |
| 4 | Infinity norm | [001](#p001) |
| 5 | Lp norm | [001](#p001) |
| 6 | Dot product | [002](#p002) |
| 7 | Cosine similarity | [002](#p002), [034](#p034) |
| 8 | Euclidean distance | [003](#p003) |
| 9 | Manhattan distance | [003](#p003) |
| 10 | Minkowski distance | [003](#p003) |
| 11 | Unit normalization | [004](#p004), [034](#p034) |
| 12 | Orthogonality | [005](#p005) |
| 13 | Cauchy–Schwarz | [005](#p005) |
| 14 | Triangle inequality | [005](#p005) |
| 15 | Unit-vector Euclidean/cosine identity | [004](#p004), [034](#p034) |
| 16 | Linear combination | [006](#p006) |
| 17 | Independence | [006](#p006), [033](#p033) |
| 18 | Rank-nullity | [007](#p007), [033](#p033) |
| 19 | Coordinate conversion | [008](#p008) |
| 20 | Operator change of basis | [009](#p009) |
| 21 | Matrix multiplication | [010](#p010), [031](#p031) |
| 22 | Transpose product | [011](#p011), [039](#p039) |
| 23 | Inverse product | [012](#p012), [039](#p039) |
| 24 | Determinant (2×2) | [012](#p012), [032](#p032) |
| 25 | Inverse (2×2) | [012](#p012) |
| 26 | Determinant properties | [012](#p012) |
| 27 | General inverse | [013](#p013) |
| 28 | Linear and affine maps | [014](#p014), [032](#p032) |
| 29 | Orthogonal matrix | [015](#p015) |
| 30 | Scalar-coordinate projection | [016](#p016), [036](#p036) |
| 31 | Subspace projection | [017](#p017) |
| 32 | Orthonormal projection | [018](#p018), [036](#p036) |
| 33 | Gram–Schmidt | [019](#p019) |
| 34 | Eigenvalue | [020](#p020), [037](#p037), [040](#p040) |
| 35 | Diagonalization | [021](#p021), [037](#p037) |
| 36 | Spectral theorem | [020](#p020) |
| 37 | Trace/determinant from eigenvalues | [020](#p020) |
| 38 | SVD | [022](#p022), [035](#p035) |
| 39 | Rank and best rank-k truncation | [023](#p023), [038](#p038) |
| 40 | Truncation errors | [023](#p023) |
| 41 | Matrix norms | [023](#p023), [038](#p038) |
| 42 | Condition number | [024](#p024), [035](#p035), [098](#p098), [100](#p100) |
| 43 | Pseudoinverse | [025](#p025) |
| 44 | Rayleigh quotient and PSD | [026](#p026) |
| 45 | Factorizations and PageRank | [027](#p027), [028](#p028), [029](#p029), [030](#p030) |
| 46 | Derivative definition | [041](#p041) |
| 47 | Constant/sum rules | [042](#p042) |
| 48 | Power rule | [042](#p042) |
| 49 | Exponential | [043](#p043) |
| 50 | Logarithm | [044](#p044) |
| 51 | Trigonometric | [045](#p045) |
| 52 | Product rule | [046](#p046) |
| 53 | Quotient rule | [047](#p047) |
| 54 | Chain rule | [048](#p048) |
| 55 | Fundamental theorem of calculus | [049](#p049) |
| 56 | Power integration | [050](#p050) |
| 57 | Integration by parts | [051](#p051) |
| 58 | Gradient | [052](#p052) |
| 59 | Directional derivative | [052](#p052) |
| 60 | Jacobian | [053](#p053) |
| 61 | Hessian | [054](#p054), [055](#p055) |
| 62 | Two-variable stationary test | [054](#p054), [055](#p055) |
| 63 | Total derivative | [056](#p056) |
| 64 | Jacobian composition | [057](#p057) |
| 65 | Reverse-mode gradient | [058](#p058) |
| 66 | Linearization | [059](#p059) |
| 67 | Second-order multivariate Taylor | [060](#p060) |
| 68 | Taylor polynomial | [061](#p061) |
| 69 | Maclaurin examples | [061](#p061), [062](#p062) |
| 70 | Linear gradient | [063](#p063) |
| 71 | Squared norm gradient | [063](#p063) |
| 72 | Quadratic gradient | [064](#p064) |
| 73 | Least-squares gradient/Hessian | [065](#p065) |
| 74 | Log-determinant | [066](#p066) |
| 75 | Trace differential | [067](#p067) |
| 76 | Matrix inverse differential | [068](#p068) |
| 77 | Linear layer batch gradients | [069](#p069) |
| 78 | Central directional finite difference/HVP | [070](#p070), [071](#p071) |
| 79 | Gradient descent | [072](#p072), [097](#p097) |
| 80 | Mini-batch gradient | [073](#p073), [097](#p097) |
| 81 | Momentum (one convention) | [074](#p074) |
| 82 | AdaGrad | [075](#p075) |
| 83 | RMSProp | [076](#p076) |
| 84 | Adam first moment | [077](#p077), [078](#p078) |
| 85 | Adam second moment | [077](#p077), [078](#p078) |
| 86 | Adam bias correction | [077](#p077), [078](#p078) |
| 87 | Adam | [077](#p077), [078](#p078) |
| 88 | AdamW | [078](#p078) |
| 89 | Global gradient clipping | [079](#p079) |
| 90 | Regularized objective | [080](#p080) |
| 91 | Lasso/ridge penalties | [080](#p080), [081](#p081) |
| 92 | Convexity | [082](#p082) |
| 93 | L-smoothness | [083](#p083) |
| 94 | Strong convexity | [083](#p083) |
| 95 | Descent lemma | [084](#p084) |
| 96 | Quadratic GD stability | [085](#p085), [098](#p098), [099](#p099) |
| 97 | Newton update | [086](#p086), [099](#p099) |
| 98 | Equality Lagrangian | [087](#p087) |
| 99 | KKT | [088](#p088) |
| 100 | Linear regression | [089](#p089) |
| 101 | Simple least-squares coefficients | [090](#p090) |
| 102 | MSE/MAE/RMSE | [091](#p091) |
| 103 | OLS | [092](#p092) |
| 104 | Ridge | [093](#p093), [100](#p100) |
| 105 | Gauss–Newton/LM | [094](#p094) |
| 106 | Regression fit | [095](#p095), [096](#p096) |
| 107 | Arithmetic/weighted means | [101](#p101) |
| 108 | Population/sample variance | [102](#p102) |
| 109 | Standard deviation | [102](#p102) |
| 110 | Sample covariance | [103](#p103) |
| 111 | Population covariance | [104](#p104) |
| 112 | Correlation | [103](#p103) |
| 113 | Z-score/min–max | [105](#p105) |
| 114 | PMF/PDF normalization | [106](#p106), [107](#p107) |
| 115 | CDF | [106](#p106), [107](#p107) |
| 116 | Expectation | [107](#p107), [108](#p108), [134](#p134) |
| 117 | Expectation linearity | [109](#p109) |
| 118 | Variance identity and scaling | [108](#p108), [109](#p109) |
| 119 | Variance of linear combination | [110](#p110) |
| 120 | Vector covariance | [110](#p110) |
| 121 | Complement and union | [111](#p111) |
| 122 | Conditional | [112](#p112) |
| 123 | Independence | [112](#p112), [135](#p135) |
| 124 | Bayes | [113](#p113) |
| 125 | Total probability | [113](#p113) |
| 126 | Marginalization | [114](#p114) |
| 127 | Total expectation/variance | [115](#p115) |
| 128 | Joint factorization | [116](#p116), [199](#p199) |
| 129 | Bernoulli | [117](#p117) |
| 130 | Categorical | [118](#p118), [198](#p198), [199](#p199) |
| 131 | Binomial | [119](#p119), [135](#p135) |
| 132 | Poisson | [120](#p120) |
| 133 | Uniform continuous | [121](#p121) |
| 134 | Exponential | [122](#p122) |
| 135 | Normal | [123](#p123) |
| 136 | Multivariate normal | [124](#p124) |
| 137 | Mahalanobis distance | [124](#p124), [125](#p125) |
| 138 | MLE | [126](#p126) |
| 139 | MAP | [127](#p127) |
| 140 | Gaussian regression NLL | [128](#p128) |
| 141 | LLN/CLT | [129](#p129), [136](#p136) |
| 142 | SEM | [129](#p129), [134](#p134), [136](#p136) |
| 143 | Mean confidence interval | [130](#p130) |
| 144 | Two-sided z p-value | [131](#p131) |
| 145 | Error rates and power | [132](#p132) |
| 146 | Squared error decomposition | [133](#p133) |
| 147 | Column means and centering | [137](#p137) |
| 148 | Sample covariance matrix | [137](#p137), [144](#p144), [146](#p146) |
| 149 | PCA objective (one direction) | [138](#p138), [145](#p145), [150](#p150) |
| 150 | PCA stationarity | [138](#p138) |
| 151 | PCA objective (k directions) | [139](#p139) |
| 152 | PCA coordinates | [140](#p140), [147](#p147) |
| 153 | PCA reconstructed matrix | [140](#p140), [147](#p147) |
| 154 | Explained variance ratio | [139](#p139), [144](#p144), [145](#p145), [148](#p148) |
| 155 | Cumulative EVR | [139](#p139), [148](#p148) |
| 156 | PCA via SVD | [141](#p141), [146](#p146), [149](#p149) |
| 157 | Squared reconstruction loss | [142](#p142), [149](#p149) |
| 158 | PCA whitening | [143](#p143), [150](#p150) |
| 159 | Affine/activation | [151](#p151) |
| 160 | Sigmoid | [152](#p152) |
| 161 | Tanh | [153](#p153) |
| 162 | ReLU | [154](#p154) |
| 163 | GELU | [155](#p155) |
| 164 | GELU tanh approximation | [155](#p155) |
| 165 | SiLU/SwiGLU | [156](#p156), [157](#p157) |
| 166 | Softmax | [158](#p158) |
| 167 | Log-sum-exp | [159](#p159) |
| 168 | Softmax Jacobian | [160](#p160) |
| 169 | Cross-entropy/NLL | [161](#p161) |
| 170 | Softmax-CE gradient | [162](#p162) |
| 171 | Binary CE | [163](#p163) |
| 172 | Stable binary CE | [164](#p164) |
| 173 | Backprop delta | [165](#p165) |
| 174 | Backprop weight/bias | [165](#p165) |
| 175 | LayerNorm | [166](#p166) |
| 176 | RMSNorm | [167](#p167) |
| 177 | Residual Jacobian | [168](#p168) |
| 178 | Attention projections | [169](#p169) |
| 179 | Attention scores/output | [170](#p170) |
| 180 | Multi-head attention | [171](#p171) |
| 181 | Transformer blocks | [172](#p172) |
| 182 | FFN | [173](#p173) |
| 183 | RoPE | [174](#p174) |
| 184 | Autoregressive NLL/perplexity | [175](#p175) |
| 185 | Entropy/KL | [176](#p176) |
| 186 | Mutual information | [177](#p177) |
| 187 | Temperature softmax | [178](#p178), [198](#p198) |
| 188 | InfoNCE | [179](#p179) |
| 189 | Distillation | [180](#p180) |
| 190 | DPO and KL-regularized RL | [181](#p181), [182](#p182) |
| 191 | Classification metrics | [183](#p183) |
| 192 | Brier score (binary) | [184](#p184) |
| 193 | Welford online variance | [185](#p185) |
| 194 | Machine epsilon (normal binary precision) | [186](#p186) |
| 195 | Affine quantization/dequantization | [187](#p187), [195](#p195) |
| 196 | Uniform rounding error | [187](#p187), [188](#p188) |
| 197 | Online softmax recurrence | [189](#p189) |
| 198 | Dense matmul/attention work | [031](#p031), [190](#p190), [195](#p195), [197](#p197), [200](#p200) |
| 199 | KV-cache storage | [191](#p191), [196](#p196), [197](#p197), [200](#p200) |
| 200 | Roofline/Amdahl | [192](#p192), [193](#p193), [197](#p197), [200](#p200) |
| 201 | LoRA | [194](#p194) |


# Final self-assessment

- [ ] Solve each problem independently, then reproduce the formula from memory.

- [ ] Re-derive projections, OLS, PCA, attention scaling and softmax-CE gradient using the main handbook.

- [ ] Check dimensions, numerical precision, masks, denominators, assumptions and output units before comparing implementations.

- [ ] Convert at least 10 difficult examples into NumPy/PyTorch assertions.

- [ ] Explain why an ideal roofline, KV-cache or speedup result is not an elapsed-time benchmark.

**Verification scope:** the workbook was checked for exactly 200 unique numbered problems, complete worked-answer fields, and full coverage of the 201 numbered formula entries. 134 computational expressions used for numerical output were evaluated, and 67 independent numerical assertions across the seven sections passed. These checks include linear solves, matrix derivatives, optimizer steps, covariance/PCA, network backpropagation, normalization, attention, quantization and serving calculations. The examples are synthetic; no actual hardware performance claim is made. A structural and arithmetic review does not constitute formal verification of every derivation.


---
End of workbook.
