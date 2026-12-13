# Real pole groups and the boundary of the geometric-mean rule

Fix $0<\ell<h$, $k$ sites $\ell\le x_1\le\cdots\le x_k\le h$ and a partition of these **ranks** into $m$ consecutive groups of specified sizes. The sorted positive poles $s_i$ are constant within each group. Write
$$
 R(t)=\prod_i\frac{t-x_i}{t+s_i},\qquad \rho=\max_{[\ell,h]}|R|.
$$

**Theorem.** Suppose the product of the largest $j$ poles is at most the product of the largest $j$ sites for every $1\le j\le k$. There is a unique minimizer of $\rho$. It takes each pole equal to its group geometric mean (GM) and has equal ripple. This includes the paired Zolotarev optimum for $m=k$. For $1<m<k$ the exact half-plane test alone allows a strict improvement over this minimizer.

## Construction and proof

Put $u_i=\log x_i$, $v_i=\log s_i$. Replacing $v$ by the within-group means of $u$ increases every upper partial sum weakly, since the sums interpolate linearly in each group. Hence it increases $\sum_i\log(t+e^{v_i})$ for every $t>0$, strictly unless unchanged. Indeed the sums of $(v_i-a)_+$ are maxima of the upper partial sums minus $ja$, including $j=0$, and the logarithm here is an increasing strictly convex function of $v_i$. The same argument with $\log(\omega^2+e^{2v_i})$ gives the required boundary test $\prod_i |i\omega-s_i|/|i\omega+x_i|\le1$. The maximum principle gives the half-plane test.

For fixed poles define
$$
 A(t)=\log\frac{t-\ell}{h-t},\qquad B(s)=\log\frac{s+\ell}{s+h},
 \qquad \Phi(t)=\sum_i 2\arctan e^{(A(t)-B(s_i))/2}.
$$
The fixed-pole minimizer has sites $\Phi(x_j)=(j-1/2)\pi$ and equals
$$
 (-1)^k\cos\Phi(t)\;\operatorname{sech}\left(\sum_i\operatorname{arcosh}
 \frac{h+\ell+2s_i}{h-\ell}\right).
$$
Indeed the cosine and sine of each summand have denominator $(h-\ell)(t+s_i)$ and numerators $2h\ell+(h+\ell)s_i-(h+\ell+2s_i)t$ and $2\sqrt{(h-t)(t-\ell)(h+s_i)(\ell+s_i)}$. Expanding the cosine of the sum gives a rational function, normalized above to one at infinity. It alternates at $k+1$ points. Any such alternant is uniquely optimal for fixed denominator. For a competing filter of no greater norm, its numerator differs from the alternating numerator by a polynomial of degree at most $k-1$ with weak alternating signs at the peaks. Its order-$k$ divided difference vanishes, forcing every value to vanish.

Update the log poles to the group means of these new log sites. This self-map of the sorted group box contracts in the sup norm with factor at most $((\sqrt h-\sqrt\ell)/(\sqrt h+\sqrt\ell))^2$. Implicit differentiation gives a positive weighted average of $dB(s_i)$ for $dA(x_j)$. The maximum of $dB/d\log s$ and of $d\log t/dA$ are each the square root of the displayed factor. There is exactly one fixed point. Newton iteration may accelerate its computation.

**Why coupled optimality forces alternation.** A GM minimizer exists by compactness. A site at an endpoint can be moved inward to decrease every active peak, since the derivative of $\log|R(y)|$ in $u_i$ is
$$
 M_{ij}-C_{ij},\quad M_{ij}=\frac{y_j}{y_j+s_i},\quad C_{ij}=\frac{y_j}{y_j-x_i},\qquad y=y_j .
$$
Move a whole tied endpoint run if needed. For coincident interior sites split the outer two of a tied run by opposite log increments. The numerator log strictly decreases near all peaks by strict concavity. The denominator log stays fixed within a group or increases by convexity across groups. Compactness excludes a compensating maximum away from the peaks for small changes. Thus sites are distinct and interior. There is one peak in each gap by strict log concavity in $\log y$ and the two outer peaks occur at the endpoints. Write $y_0<x_1<y_1<\cdots<x_k<y_k$.

Every $k$ columns of $M-C$ are independent. Here is the independent reviewer's argument. Append rows $C_0=M_0=1$ above and $C_{k+1}=M_{k+1}=0$ below. Form the square matrix of row differences $L_i=(C_i-C_{i+1})-(M_i-M_{i+1})$, $0\le i\le k$. Off the diagonal $C_{ij}-C_{i+1,j}<0$ because $y_j/(y_j-x)$ increases on each side of $y_j$. Also $M_{ij}-M_{i+1,j}\ge0$. Thus $L$ has strictly negative off-diagonals and zero column sums. Every principal $k\times k$ submatrix is strictly column diagonally dominant, proving the claim since $L$ is obtained by row operations on $M-C$. With at most $k$ active peaks one could choose log-site increments decreasing them all. All $k+1$ must therefore alternate, proving the theorem's GM claim by fixed-point uniqueness.

## Cost of grouping

For any half-plane-admissible choice, including choices outside the theorem, $D(y)=\sum_i\log((e^y+x_i)/(e^y+s_i))\ge0$. This follows from the maximum principle on $\prod(z+s_i)/(z+x_i)$, which has the same boundary modulus. Thus the paired optimum $\rho_Z$ is a lower bound. If $G$ denotes the GM optimum and $Z\to G$ the paired sites with poles replaced by group GMs, then
$$
 e^{\min D_G}\le\rho_G/\rho_Z\le e^{\max D_{Z\to G}},
$$
with extrema over the log spectral interval. Indeed divide each grouped filter by its paired version with the same sites.

For the theorem's partial-sum condition $D=K*W$, with $K(t)=1/(4\cosh^2(t/2))$ and $W(a)=\sum_i[(u_i-a)_+-(v_i-a)_+]\ge0$, by integrating twice. Since $K''\ge-K/2$, a log mesh including endpoints of maximal gap $d<4$ gives $\max D\le\max_{\rm mesh}D/(1-d^2/16)$ by Taylor expansion around a maximum. For exact GMs the group contributions to $W$ have disjoint interiors and peak at their means. Thus $\max D\le\max W=\max_J\frac12\sum_{i\in J}|u_i-\bar u_J|\le\delta\max_J\lfloor |J|^2/4\rfloor/2$ for maximum adjacent log spacing $\delta$. The last inequality sums upper-minus-lower pair differences across the mean and divides by group size. To minimize this coarse bound $\max W$ for fixed sites, threshold the group cost and greedily take the longest feasible groups. Adding an outer site cannot reduce the cost, so this uses the fewest groups at that threshold.

## Strict improvement under the exact test

At a GM optimum with $1<m<k$, the polynomial $\prod_i(q+x_i^2)-\prod_i(q+s_i^2)$ has zero leading and constant coefficients and strictly positive internal coefficients. Within each nonsingleton group, apply AM–GM to the products of each proper nonempty subset size and then multiply the group polynomials. Transfer a small amount of **total** log pole mass from a lower to a higher group, divided by their respective sizes. All internal coefficients remain positive and the constant stays zero. This proves the half-plane bound, while strict convexity increases $\prod_i(t+s_i)$ for every $t>0$, decreasing $\rho$. For a pair containing at least one nonsingleton, the argument works on the pair alone. Explicitly, write $a_r,b_r$ for the respective internal coefficients of the two monic polynomials before the transfer. Any positive transfer $d\le\tfrac12\min_r\log(a_r/b_r)$ suffices, since each product of squared poles increases by at most a factor $e^{2d}$. Use a smaller $d$ if needed to preserve sorted ranks. Recheck the coefficient inequalities including the constant on the actual stored dyadics.

If testing the pair separately, place the donor before the recipient. If relying on slack across all groups, place the donor first and recipient last. The donor alone passes and untouched groups add nonnegative boundary slack. Within each group order sites from large to small. For fixed $q=\omega^2$, the partial sums of $\log((q+x_i^2)/(q+s_i^2))$ have nonincreasing increments within that group, so completed-group tests imply every prefix test. Rounding, intermediate filter growth, solve errors and the final fit still need separate checks.
