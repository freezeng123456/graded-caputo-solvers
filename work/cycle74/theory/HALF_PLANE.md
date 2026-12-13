# A uniform fractional resolvent bound for positive real snapshots

Let \(x>0\), \(0\le a\le1\), \(\Re z\ge0\), and \(f(x)=(x^a+z)^{-1}\).
There exist a constant \(c\) and a locally finite complex measure on
\(\Re t\ge0\), independent of \(x\), such that
\[
 f(x)=c+\int\frac{d\mu(t)}{x+t},\qquad
 |c|+\int\frac{d|\mu|(t)}{|x+t|}\le 2|f(x)|.
\]
The factor is one for \(a=0\) (constant), \(a=1\) (unit atom at \(z\)),
and for real \(z\ge0\) (positive density). We do not claim optimality.

## Rotating the cut

Assume \(0<a<1\). Write \(z=r e^{i\theta}\), \(|\theta|\le\pi/2\),
taking \(\theta=0\) if \(r=0\). Set \(u=e^{-i\theta}x\),
\(\eta=(1-a)\theta\), \(Z=r e^{i\eta}\), \(\delta=(1-a)\pi\).
Then \(f(x)=e^{-ia\theta}F_Z(u)\), where \(F_Z(w)=1/(w^a+Z)\)
uses the principal branch in the slit plane. If \(r>0\), then
\(|\arg(-Z)|=\pi-|\eta|>a\pi\). Thus there is no pole in this plane
or on either lip of the cut, even when the original shift is purely imaginary.

Apply Cauchy's formula to \(F_Z(w)/(w-u)\) in a slit annulus. The large
circle contributes \(O(R^{-a})\), and the small one \(O(\epsilon)\) for
\(r>0\) or \(O(\epsilon^{1-a})\) for \(r=0\). On compact subintervals
of the cut both boundary limits exist. Their difference gives
\[
 F_Z(u)=\int_0^\infty\frac{g_Z(y)}{u+y}\,dy,\quad
 g_Z(y)=\frac{F_Z(-y-i0)-F_Z(-y+i0)}{2\pi i}
 =\frac{\sin(\pi a)y^a}{\pi(Z+y^ae^{i\pi a})(Z+y^ae^{-i\pi a})}.
\]
The density is \(O(y^{-a})\) at infinity and at worst \(O(y^{-a})\)
at zero. The weighted integral converges absolutely. Take \(c=0\)
and push \(e^{i\eta}g_Z(y)\,dy\) forward by \(t=e^{i\theta}y\).
This construction uses the slit plane of the rotated variable. Keeping
the original cut can encounter a pole when \(|\arg z|\ge(1-a)\pi\).

## Bounding the weighted variation

For \(r>0\) let \(v=y^a/r\), \(D=(v-1)^2\), and \(s=\sin(a\pi/2)\).
The modulus of the denominator product in \(g_Z\), divided by \(r^2\),
is the geometric mean of \(D+4v\sin^2((\delta\pm\eta)/2)\).
Both half-angle sines are nonnegative. By
\(\sqrt{(D+b^2)(D+d^2)}\ge D+bd\) for \(b,d\ge0\), this mean is at least
\[
 D+4v\big(\sin^2(\delta/2)-\sin^2(\eta/2)\big).
\]
Since \(|\eta|\le\delta/2\), the real-shift density \(g_r\) satisfies
\[
 |g_Z|\le A g_r,\qquad
 A=\frac{1}{1-\sin^2(\delta/4)/\sin^2(\delta/2)}
 =\frac{2(1+s)}{1+2s}.
\]
To include the rotated kernel, apply Cauchy–Schwarz with \(g_r\ge0\).
Writing \(X=x^a\), we obtain
\[
 \left(\int_0^\infty\frac{g_r(y)}{|x+e^{i\theta}y|}\,dy\right)^2
 \le\frac{1}{r+X}\int_0^\infty
 \frac{g_r(y)(x+y)}{|x+e^{i\theta}y|^2}\,dy
 =\frac{r+LX}{(r+X)|r+Xe^{ia\theta}|^2},
\]
where \(L=\cos((a-1/2)\theta)/\cos(\theta/2)\).
Indeed the last integral is
\(\Re[(1+e^{i\theta})/(r+Xe^{ia\theta})]/(1+\cos\theta)\),
by the same slit-plane formula for \(F_r\).
Also \(|X+z|\le|r+Xe^{ia\theta}|\).
The cosine ratio \(L\) increases with \(|\theta|\) because
\(b\tan(b|\theta|)\) increases for \(0\le b\le1/2\).
Consequently \(1\le L\le s+\cos(a\pi/2)\le1+s\).
The normalized weighted variation is at most
\[
 A\sqrt{(r+LX)/(r+X)}\le A\sqrt{1+s}\le2,
\]
where the last inequality follows from
\((1+2s)^2-(1+s)^3=s+s^2-s^3\ge0\).
The case \(r=0\) follows directly from \(g_0(y)=\sin(\pi a)y^{-a}/\pi\).

## Interpolation consequence

Let \(s_j>0\) be distinct and let \(I_k\) interpolate at these nodes
in \(\mathrm{span}\{1/(x+s_j)\}_{j=1}^k\).
Write \(P_k(w)=\prod_j(w-s_j)/(w+s_j)\).
For the kernel \(K_t(x)=1/(x+t)\),
\[
 K_t(x)-I_kK_t(x)=K_t(x)P_k(x)P_k(t).
\]
Indeed, the proposed interpolant has the right values and its apparent
pole at \(-t\) cancels since \(P_k(-t)P_k(t)=1\). At \(t=s_j\)
the kernel belongs to the space. Also \(1-I_k1=P_k\).
Each term in the finite interpolation formula is absolutely integrable
against the measure after including its kernel at the corresponding node.
Using \(|P_k(t)|\le1\) gives
\[
 |f(x)-I_k f(x)|\le 2|P_k(x)|\,|f(x)|.
\]
For positive definite Hermitian \(H\), the spectral theorem gives
\(\|(f(H)-(I_k f)(H))b\|_2
\le2\max_{\lambda\in\sigma(H)}|P_k(\lambda)|\cdot\|f(H)b\|_2\)
for every \(b\), including all combinations of source columns.
This is an exact-arithmetic bound for this specific interpolant.
Floating-point construction, storage and evaluation need their own bounds.

## Related work

* [Batty, Gomilko and Tomilov, Appendix, Proposition 5.1 and (5.2)](https://arxiv.org/pdf/1602.00494#page=35)
  give Kato's fractional resolvent formula for a complex shift in the
  sector \(|\arg Z|<(1-a)\pi\). The rotation above places \(Z\) inside
  that sector. Their stated norm estimate scales with \(1/|Z|\).
* [Danczul, Hofreither and Schöberl, (18), (26) and Theorems 4 and 7](https://arxiv.org/pdf/2103.13068#page=11)
  use mirrored rational interpolation and Zolotarev products to bound
  rational Krylov approximations of resolvents with nonnegative real
  shifts and functions including Cauchy–Stieltjes integrals.
  [Massei and Robol](https://link.springer.com/article/10.1007/s10543-020-00826-z)
  develop the related pole selection and convergence theory.

The ingredient established here is a relative bound on the absolute
integral on a shift-dependent ray, uniform up to the imaginary axis and in
the order. These references establish close precedents. A targeted search
does not establish novelty.
