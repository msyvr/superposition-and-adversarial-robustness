# Mathematics behind the P3 diagnostic

These are explanations of the **selected retained fits**, not replacement P3 predictions. The original P3 validation remains failed. The identities below are standard; no novelty claim is made for them. Full derivations are also retained in the local weekly research record and the main derivations document; PDF and TeX files are excluded from this repository upload by request.

## 1. Three different counts

Let W have n columns in R^m. The toy stored-column count is

$$N_{stored}=\sum_{i=1}^n 1\{\|W_{:i}\|_2\geq0.5\}.$$

It refers to the known source dictionary, irrespective of what a separately fitted SAE learns.

For SAE encoder rows a_j, biases d_j, and hidden input h, define z_j(h)=max(a_j^T h+d_j,0). On N measurement rows, let T_j=sum_r z_j(h_r). The active-atom count is the number of positive T_j. The effective count instead uses activity shares. The implementation computes

$$v_j=T_j/\sum_kT_k,\quad q_j=(v_j+\epsilon)/(1+K\epsilon),\quad N_{eff}=\exp[-\sum_jq_j\log q_j],\quad \epsilon=10^{-10}.$$

For nonnegative masses with positive total, the denominator follows because the v_j sum to one. Ignoring the tiny smoothing, L equally used atoms give N_eff=L. With the same L active atoms but one dominant mass, entropy and N_eff decrease. Thus neither the definition nor accurate reconstruction equates N_eff with N_stored. The tiny smoothing gives nominally inactive atoms a small entropy contribution; numerical comparisons retain it.

## 2. Why 2m signed coordinate atoms can reconstruct n source features

Assume q_1,...,q_m is an orthonormal basis of R^m, use encoder/decoder rows +q_j and -q_j, and zero biases. This is a constructive example, not an optimality theorem for the penalized SAE.

For any scalar u, max(u,0)-max(-u,0)=u. The tied reconstruction is therefore

$$\hat h=\sum_{j=1}^m q_j[\max(q_j^Th,0)-\max(-q_j^Th,0)]
=\sum_{j=1}^m q_jq_j^Th=h.$$

The final equality follows from completeness of the orthonormal basis. This holds for every h, regardless of its distribution and regardless of the number of columns that generated h=W x. At m=20, forty signed atoms suffice for exact unpenalized reconstruction. This does **not** imply the trained optimizer must return them, that its norms/biases are ideal, or that all forty have equal usage. The actual dictionaries are checked separately.

## 3. Exact moments of the actual toy input

For each independent coordinate, x_i=B_i U_i with B_i Bernoulli(p), U_i uniform on [0,1], independent of B_i and all other coordinates. Then

$$E[x_i]=E[B_i]E[U_i]=p/2,\qquad E[x_i^2]=E[B_i^2]E[U_i^2]=p/3,$$

so Var(x_i)=p/3-p^2/4. Independence makes off-diagonal input covariances zero. Consequently, for a fixed checkpoint W,

$$\mu=E[h]=(p/2)W\mathbf1,\qquad
\Sigma=\operatorname{Cov}(h)=(p/3-p^2/4)WW^T.$$

These identities are exact under the stated input law; no Gaussian approximation is involved. Since E||h||^2=||mu||^2+tr(Sigma), the fraction of uncentered energy attributable to the mean is

$$f=\frac{\|\mu\|^2}{\|\mu\|^2+\operatorname{tr}\Sigma}.$$

Different W can have similar WW^T and very different W1. Thus similar centered covariance need not imply similar mean. For the two index-7 checkpoints, exact f is approximately 0.00012733 (restart 1) versus 0.48023568 (restart 6). Expressed as percentages these are **0.012733% and 48.023568%**, not 0.012733 and 48.023568 as fractions.

For positive covariance eigenvalues lambda_j, the covariance entropy rank is exp[-sum_j r_j log(r_j)], r_j=lambda_j/sum_k lambda_k, using the continuous convention 0 log 0=0. It describes centered dimensional spread, not SAE count or source-feature number. Here the two ranks are about 19.99906 and 19.88017, despite the large SAE-count difference.

## 4. Gaussian positive-part moment

Assume Y is normal with mean nu and variance s^2, s>0. With a=nu/s and standard normal density phi and cumulative distribution Phi,

$$E[Y_+]=\int_{-a}^{\infty}(\nu+s u)\phi(u)\,du
=\nu\Phi(a)+s\phi(a).$$

The first integral uses normal symmetry: integral from -a to infinity of phi is Phi(a). The second uses phi'(u)=-u phi(u), so integral from -a to infinity of u phi(u) equals phi(-a)=phi(a). If s=0, Y is constant and E[Y_+]=max(nu,0). This separate case prevents division by zero.

## 5. Ideal mean-aligned signed-basis reference

Additional assumptions: h is Gaussian N(mu,sigma^2 I), the signed orthonormal dictionary of section 2 is used, and one basis axis is parallel to mu. If mu=0, choose any axis. Put t=||mu||/sigma. Expected activity of its positive and negative mean-axis atoms is

$$A_+=\sigma\phi(t)+\|\mu\|\Phi(t),\quad
A_-=\sigma\phi(t)-\|\mu\|\Phi(-t).$$

Each of the remaining 2(m-1) atoms has A_0=sigma phi(0). Set T=A_++A_-+2(m-1)A_0, normalize these masses by T, apply the same K-atom smoothing as the implementation, and exponentiate entropy. These steps determine the reference count without fitting a coefficient to the observed count.

At t=0 all 2m nonsilent masses are equal, so the unsmoothed count is 2m. As t tends to infinity, A_+/T tends to one and the other shares to zero, giving unsmoothed count tending to one. Implementation smoothing produces tiny deviations from these limits. With sigma^2=tr(Sigma)/m,

$$t^2=\frac{m\|\mu\|^2}{\operatorname{tr}\Sigma}=\frac{m f}{1-f}.$$

The last substitution follows by solving the definition of f in section 3. It is an **isotropic mean-aligned reference**, not a universal function of f for every orientation or anisotropic distribution. The checkpoint inputs are bounded non-Gaussian sums, and learned dictionaries have nonideal biases/norms. Its approximate counts using exact moments are 39.9960 and 28.8482, compared with measured retained-fit means about 39.993 and 29.303. Agreement is explanatory and post hoc, not prospective validation or proof that the mean alone causally determines count.

## 6. Gaussian reference for an actual learned dictionary

Keep the actual a_j and d_j, but approximate h by N(mu,Sigma). Then the scalar encoder preactivation has mean nu_j=a_j^T mu+d_j and variance s_j^2=a_j^T Sigma a_j. Apply section 4 separately to each j, normalize expected positive-part masses and compute the same entropy. Cross-atom independence is unnecessary: the count uses marginal expected masses, not a joint activation entropy.

This calculation uses the **already fitted dictionary** and is not a source-only predictor of what training will learn. It is also not exact for the bounded original input law. Normal tails can assign mass to atoms silent on the actual sample; the resulting effective count can exceed forty, and this approximation does not systematically improve the ideal reference. For the dipped fits it gives approximately 29.419886 and 29.410569, versus measured 29.319084 and 29.286173. All reference errors are retained in the supplied JSON.

## What is and is not established

The signed reconstruction identity, independent-input moments and Gaussian integral are exact within their respective assumptions. The shapes of the actual dictionaries, activity shares and small held-out reconstruction errors are numerical observations on fourteen fits from seven selected checkpoints. The data support a reconstruction-basis and activity-concentration explanation of these mismatches. They do not validate effective count as source-feature count, prove a unique/global SAE optimum, establish the mechanism for every one of the 300 models, or test a causal mean-removal intervention.
