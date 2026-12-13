# A lower bound with any number of real snapshots

Consider the single target $h(\lambda)=1/(\lambda+iv)$, with $v=\sqrt{\ell u}$, $\kappa=u/\ell>1$. Given arbitrary nonnegative real shifts $s_i$ and arbitrary complex weights, assume
$$
 g(\lambda)=c_\infty+\sum_i c_i/(\lambda+s_i),\qquad
 F(\lambda)=1-(\lambda+iv)g(\lambda),\qquad
 \sup_{\ell\le \lambda\le u}|F(\lambda)|\le \varepsilon<1.
$$
Here the scalar approximation has to work on the entire interval. Define
$$
 \Lambda=|\ell+iv|\big(|c_\infty|+\sum_i |c_i|/(\ell+s_i)\big).
$$
This is the exact amplification of independent unit *complex* relative perturbations of the terms at the scalar test point $\ell$, relative to the target. With real signed perturbations, the worst amplification is at least $2\Lambda/\pi$ by projecting onto a direction and averaging the absolute projections over its angle. If the constant term is exact and free, the paid amplification is at least $(\Lambda-1-\varepsilon)/2$, since $|\ell+iv||c_\infty|\le 1+\varepsilon+\Lambda_{\rm paid}$.

## Quantitative obstruction

For any $\tau>0$, set
$$
 a=\arctan(1/\sqrt{\kappa}),\quad \omega=\tfrac12-2a/\pi,\quad
 M=1+(1+1/\sqrt{\kappa+1})\tau+2\tau^2,
$$
$$
 P=\max\big\{\tfrac12\omega\log 2,\ \tfrac12\log 2+
 (a/\pi)(\log(\sqrt{\kappa}/(\kappa+1))-1)\big\}.
$$
Then
$$
 \boxed{\Lambda\ge \tau\left[\exp\left(\frac{\omega\log(1/\varepsilon)+P-\log(2M)}{1-\omega}\right)-1\right].}
$$

For $\varepsilon=10^{-6}$, [exact rational checks](lower74.py) give these strict integer lower bounds. More ratios and the choices of $\tau$ are in [the table](lower.csv).

| $\kappa$ | all terms | constant free |
|---:|---:|---:|
| 10 | 31 | 15 |
| 100 | 2,941 | 1,470 |
| 1,000 | 22,772 | 11,385 |
| 10,000 | 47,720 | 23,859 |
| 1,000,000 | 66,270 | 33,134 |
| $2^{28}/17$ | 68,195 | 34,097 |

This result allows arbitrary oversampling and arbitrary choice of positive poles. It does not predict the errors of a particular sparse solver. It bounds a certificate based only on independent relative snapshot allowances for a fixed linear combination over the interval. It does not apply to structured cancellation among errors, data-dependent approximation on a smaller spectrum, or a cascade whose perturbations enter different equations. For example, exact sequential rational filters can be expanded into sums of real resolvents, but perturbations of their intermediate states have a different transfer map.

## Proof

For $c\in \mathbb C$, use $C(c)=\begin{pmatrix}|c|&c\\\bar c&|c|\end{pmatrix}\succeq 0$. In the lower half-plane form
$$
 S(\lambda)=\frac v\Lambda\left(C(c_\infty)+\sum_i\frac{C(c_i)}{\lambda+s_i}\right),\quad
 D(\lambda)=\det(I-i\tau S(\lambda)),\quad H(\lambda)=\frac{v F(\lambda)}{(\lambda-iv)D(\lambda)}.
$$
Here $\Lambda>0$ by $\varepsilon<1$. The Hermitian imaginary part of $S$ is positive semidefinite. Thus
$$
 |D|^2=\det(I+2\tau\operatorname{Im}S+\tau^2S^*S)\ge 1+\tau^2|S_{12}|^2.
$$
Consequently $H$ is analytic, $|H|\le 1+\Lambda/\tau$ since $|\lambda+iv|\le |\lambda-iv|$ there, and $|H(x)|\le \varepsilon v/|x-iv|$ for $x\in [\ell,u]$.

At $\lambda=-iv$ we claim $|D|\le M$. The sum of the nuclear norms of the individual summands of $S$ is at most 2 because $v(\ell+s)\le |\ell+iv||s-iv|$ by Cauchy–Schwarz, with the limiting ratio valid for the constant. Hence $\|S\|_F\le 2$. At this point
$$
 \operatorname{Im}\operatorname{tr}S
 \le \max_{s\ge 0}\frac{2v^2(\ell+s)}{|\ell+iv|(s^2+v^2)}
 =1+1/\sqrt{\kappa+1}.
$$
The equality follows by maximizing $(x+\ell/v)/(1+x^2)$ with $x=s/v$. Apply the arithmetic-geometric mean to the two squared singular values of $I-i\tau S$ to obtain
$$
 |D|\le 1+\tau\operatorname{Im}\operatorname{tr}S+\tau^2\|S\|_F^2/2\le M.
$$
Since $F(-iv)=1$, we have $|H(-iv)|\ge 1/(2M)$.

The Poisson mean bound for $\log |H|$ at $-iv$ follows also by mapping the half-plane to the disk centered there and using subharmonicity. The bounded rational function has at most removable singularities on the boundary. Setting $x=v\tan \theta$ sends the Poisson measure to $d\theta/\pi$. The interval covers $\theta\in [a,\pi/2-a]$ of mass $\omega$. Therefore
$$
 -\log(2M)\le \omega\log \varepsilon-(1/\pi)\int_a^{\pi/2-a} -\log\cos \theta\,d\theta
 +(1-\omega)\log(1+\Lambda/\tau).
$$
The integral divided by $\pi$ is at least $P$. Pairing $\theta$ with $\pi/2-\theta$ gives the first bound by $\sin \theta\cos \theta\le 1/2$. For the second, the full integral of $-\log\cos \theta$ on $[0,\pi/2]$ equals $(\pi/2)\log 2$ by the double angle identity. The removed tails together contribute $-\int_0^a\log(\sin \theta\cos \theta)\,d\theta$. Concavity gives $\sin \theta\cos \theta\ge (\theta/a)\sin a\cos a$ there and $\sin a\cos a=\sqrt{\kappa}/(\kappa+1)$. Rearranging proves the formula.

## A simpler paired-node bound

If $s_i=x_i>0$ and $g$ is the exact cardinal interpolant of $1/(\lambda+it)$, put $R(\lambda)=\prod_i(\lambda-x_i)/(\lambda+x_i)$ and $\rho=\sup_{[\ell,u]}|R|$. For $t$ the geometric midpoint of the widest empty log interval among $k$ nodes, the relative error at $-t$ has magnitude $1/|R(t)|\ge 1/\rho$. Every positive node satisfies $|x_i-t|/(x_i+t)\ge \tanh(\log \kappa/[4(k+1)])$. The triangle inequality at $-t$, with $|\ell+it|\ge t$ and $\ell+x_i\le t+x_i$, gives
$$
 |\ell+it|\sum_i|c_i|/(\ell+x_i)\ge 
 \tanh(\log \kappa/[4(k+1)])(1/\rho-1)/\sqrt{2}.
$$
This second obstruction uses a node-dependent query and exact cardinal interpolation. The half-plane bound above needs neither hypothesis.
