# One positive denominator for the whole shift half-line

`controls59.controls(s, x, theta, ell=17)` takes finite one-dimensional arrays and a positive integer \(\ell\). The \(k\) distinct shifts \(s_i\ge0\), \(k\) positive sites \(x_j\) and \(r\) positive trial eigenvalues \(\theta_a\) are the exact values **after binary64 conversion**. Sites and trial eigenvalues may repeat. The trial list may be empty. The arithmetic guarantee covers the controls of this supplied model. Errors in snapshots and in the projected eigensystem require separate bounds.

Let \(m=k+r\), \(X(t)=\prod_j(t+x_j)\), \(T(t)=\prod_a(t+\theta_a)\) and \(P(t)=X(t)T(t)=\sum_{j=0}^m p_jt^j\). All \(p_j>0\). For \(t\ge0\), the numbers \(w_j=p_jt^j/P(t)\) are nonnegative and sum to one. Their limiting values at infinity select column \(m\). The zero shift selects column zero.

For \(k_t(\lambda)=(\ell+t)/(\lambda+t)\), the weights multiplying normalized snapshots \(k_{s_i}(A)B\) are

\[
l_i(t)=c_i\frac{(\ell+t)\prod_{h\ne i}(t-s_h)}{X(t)},\qquad
c_i=\frac{X(s_i)}{(\ell+s_i)\prod_{h\ne i}(s_i-s_h)}.
\]

For any \(\lambda>0\),

\[
1-\frac{\sum_i l_i(t)k_{s_i}(\lambda)}{k_t(\lambda)}
=\frac{\prod_i(t-s_i)}{X(t)}
 \frac{\prod_j(\lambda-x_j)}{\prod_i(\lambda+s_i)} .
\]

Multiplying the left side by \(X(t)\) gives a polynomial of degree at most \(k\) vanishing at the \(s_i\). Substitution of \(t=-\lambda\) into that polynomial fixes the multiplier. This also checks the sign of the interpolation remainder.

The exact controls obey

\[
L^*_{ij}=c_i\frac{[t^j](\ell+t)T(t)\prod_{h\ne i}(t-s_h)}{p_j},
\qquad
K^*_{aj}=\frac{[t^j](\ell+t)P(t)/(t+\theta_a)}{p_j}.
\]

Thus \(L^*w=l(t)\) and \(K^*w=(k_t(\theta_a))_a\). Every trial control lies between 1 and \(\ell/\theta_a\), since it is a weighted average of these two values. Snapshot controls are signed. The last column has sign \((-1)^{\#\{h:s_h>s_i\}}\). If a different node is zero, the first column vanishes for row \(i\). Otherwise its sign is \((-1)^{\#\{h:s_h<s_i\}}\). Shared weights let a norm bound on every combined column extend to the half-line by convexity. Separate maximization of the two sets of controls may lose cancellation.

## Arithmetic guarantee

Returned arrays satisfy \(|L-L^*|\le L_e\) and \(|K-K^*|\le K_e\) entrywise. The shapes are \(k\times(m+1)\) and \(r\times(m+1)\), respectively. Column indices increase with polynomial degree. Treat the bounds as real inequalities and round outward in subsequent calculations.

1. Choose the largest of the exact dyadic denominators, \(d\), and use \(u=dt\). Scaling all inputs including \(\ell\) by \(d\) gives integer factors. The same \(d^{m-j}\) multiplies each numerator and denominator coefficient in column \(j\), and \(c_i\) is unchanged. Integer multiplication builds the two common polynomials. Exact synthetic division removes one known factor per row. The code checks the remainder when assertions are enabled.
2. The trial rows use direct integer ratios. For the snapshot rows, an integer magnitude \(A\) is bracketed by \(a2^e\le A<(a+1)2^e\), keeping the leading 96 bits. Multiply lower numerators and upper denominators to bound the magnitude from below, and reverse the choices for an upper bound. CPython's correctly rounded integer true division is monotone. When the two rounded endpoints agree, that is the rounded exact magnitude. Otherwise the code divides the full integer products. It restores the sign separately and uses the full ratio directly for extreme exponents. An unrepresentable result that rounds beyond the binary64 range raises an overflow error.
3. Under IEEE binary64 round-to-nearest with gradual underflow, a nonzero rounded value with absolute value in \([2^{e-1},2^e)\) incurs an absolute error at most \(\max(2^{-1074},2^{e-54})\). This uses the larger adjacent spacing at a binade boundary. A rounded zero gets radius \(2^{-1074}\). The radii themselves are representable powers of two.

## Check and cost

Run from this directory with `OPENBLAS_NUM_THREADS=1 ../../work/venv/bin/python -B controls59.py`. The independent check convolves every row's factors in the original variable using their individual integer denominators. It tests the sign and compares each reported radius with the exact error by integer cross multiplication. Cases include empty trial data, a zero shift, adjacent shifts, repeated sites and eigenvalues, and underflow.

For 32 geometric shifts from 1 to \(10^9\), 32 geometric sites and 60 geometric trial eigenvalues from 17 to \(10^8\), and \(\ell=17\), all 8,556 entries passed. Nine warm calls on the virtual Apple M3 Pro with CPython 3.9.6 and NumPy 1.26.4 gave median 27.35 ms CPU and 27.36 ms elapsed, excluding imports and the independent oracle. The four output arrays occupy 136,896 bytes, excluding working integers and Python overhead. These are construction costs. No shift sampling is required. The largest \(|L|\) was \(3.42\times10^8\) with radius \(2.98\times10^{-8}\), so this particular mesh can amplify snapshot errors substantially. The benchmark verifies arithmetic only.
