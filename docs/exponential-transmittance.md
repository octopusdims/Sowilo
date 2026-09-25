# Exponential-medium transmittance estimators

For extinction \(\sigma_t(x)\) on a ray segment \([a,b]\), these methods
estimate \(T=\exp(-\int_a^b\sigma_t(x)\,dx)\). Select the method with
`--transmittance`. Homogeneous extinction is integrated analytically; the
sampled estimators operate on the active heterogeneous support.

## Tracking

| Mode | Estimator | Control and event rate |
| --- | --- | --- |
| `dt` | Product of Bernoulli survival events. | Zero control, rate at least the local maximum extinction. |
| `rt` | Product of \(1-\sigma_t(x_i)/\lambda\). | Zero control, local majorant rate \(\lambda\). |
| `rdt` | Analytic control attenuation times Bernoulli residual tracking. | Conservative local lower extinction bound, rate bounding the nonnegative residual. |
| `rrt` | Analytic control attenuation times residual ratio weights. | Constant or polynomial control, rate bounding the absolute signed residual. |

RDT uses nonnegative residuals as Bernoulli probabilities and differs from RRT
with a minimum control. For constant control \(c\) over length \(L\), its
scalar second moment is \(E[\hat T^2]=T e^{-cL}\), hence
\(\operatorname{Var}(\hat T)=T e^{-cL}-T^2\).

Source: [Novák et al. 2014](https://cs.dartmouth.edu/~wjarosz/publications/novak14residual.html).

## Ray marching

`rm-midpoint` uses equally spaced midpoints across the active heterogeneous
length. `rm-jittered` shifts the entire equidistant comb by one shared uniform
offset. `--ray-steps` sets the number of points.

Both compute an optical-depth estimate \(\hat\tau\) and return
\(\exp(-\hat\tau)\). Jittered optical depth is unbiased, but Jensen's
inequality gives \(E[\exp(-\hat\tau)]\geq\exp(-\tau)\). Midpoint
quadrature also has deterministic integration error for general profiles.

## Power series

`ps-single` draws one order \(N\) and estimates
\(e^{-c}\prod_{i=1}^N Y_i/(N!P(N))\). The pivot \(c\) is the integrated
heterogeneous majorant. Independent points drawn proportional to that majorant
give \(Y_i=c(1-\sigma_t(x_i)/\bar\sigma_t(x_i))\).
`--series-order poisson` uses \(N\sim\mathrm{Poisson}(c)\), giving the ratio
tracking estimator with the same proposal. `--series-order geometric` uses
\(P(N=n)=p(1-p)^n\), \(p=1/(1+c)\), with the same expected order.

The following methods accumulate multiple orders:

- `ps-truncated` draws a Poisson terminal order and sums
  \(e^{-c}\sum_{k=0}^{N}\prod_{i=1}^kY_i/(k!Q_k)\), where
  \(Q_k=P(N\geq k)\). Backward Horner evaluation avoids storing every term;
  positive Poisson tails are summed directly to avoid CDF cancellation.
- `ps-recursive` adds the current weight \(W\), samples \(V=WY_k/k\), then
  continues with probability \(p=\min(1,\max_c V_c)\), setting \(W=V/p\).
  Shared RGB roulette reduces to the scalar rule for gray media.
- `ps-cmf` finds the first Poisson order \(K\) whose CDF reaches 99%, evaluates
  through \(K+1\) unconditionally, then continues to order \(k\) with
  probability \(c/k\). Samples use local mean-density guiding, with each
  majorant residual divided by the point PDF.
- `ps-cmf-majorant` uses the same pivot and roulette as `ps-cmf`, with
  majorant-proportional point sampling.

All tails remain randomized without a fixed maximum order. The CMF quantile
uses probabilities relative to the Poisson mode. Nonnegative series terms and
single-term PMF compensation are evaluated in the log domain to avoid overflow
before attenuation. Mean-density guiding retains positive proposal support in
cells whose mean is zero but whose majorant is positive.

Sources: [Georgiev et al. 2019, Equations 28–30](https://cs.dartmouth.edu/~wjarosz/publications/georgiev19integral.html),
[Kettunen et al. 2021, Equations 17–18](https://arxiv.org/html/2102.10294v1).

## Unbiased ray marching

`urm` combines mean-density warping, combed optical-depth samples, endpoint
matching, leave-one-out pivots, elementary symmetric means and randomized
series continuation. For tuple size \(M\), each tuple estimates negative
optical depth:

\[
X_i=-\frac1M\sum_{j=0}^{M-1}f((u_i+j)/M)
    -\frac{1/2-u_i}{M}[f(1)-f(0)].
\]

Here \(f\) includes the warp Jacobian; the endpoint term is enabled for
\(M\geq6\). Physical ray endpoints and one-sided guide rates determine the
endpoint values directly. Continuous compact-support boundaries have zero
density, avoiding inversion of a near-one variate through a low-mass cell.
Ordered tuple points reuse a forward inverse-CDF cursor.

Continuation has \(P(N\geq1)=P(N\geq2)=0.1\), followed by
\(P(N\geq k)=P(N\geq k-1)\min(2/k,1)\). Each of the \(N+1\) samples
serves as a pivot, excluded from its own residual set. Elementary symmetric
means \(m_k\) average distinct \(k\)-fold products of those residuals:

\[
\widehat T=\frac1{N+1}\sum_{j=1}^{N+1}e^{X_j}
       \sum_{k=0}^{N}\frac{m_k(\{X_i-X_j:i\ne j\})}{k!P(N\geq k)}.
\]

Fresh integer rejection trials implement rational continuation probabilities
without truncating the tail to a floating-point lattice. The combined
coefficient \(1/(k!Q_k)=10\,2^{1-k}\) avoids separate factorial overflow and
survival-probability underflow.

`urm-biased` returns \(e^{X_1}\) from one longer tuple. Tuple sizes use the
majorant-minus-minorant optical depth in the fit from Equation 41; `urm` divides
the fitted size by 1.3194528, rounds and bounds it below by one. `urm-biased`
retains the bias introduced by exponentiating sampled optical depth.

GPU scratch space grows to the sampled order. An insufficient-capacity batch
is replayed with identical seeds and sample indices; film, AOVs and query
statistics are committed only after a successful pass. There is no fixed
maximum order, and negative finite estimates are preserved.

Source: [Kettunen et al. 2021, Algorithms 1, 2, 4, 5 and 6](https://arxiv.org/html/2102.10294v1).

## Functional distance sampling

`--volume-guide estimator` uses a replayable random transmittance function
\(G(t;\omega)\): the same ray seed and floating-point position give the same
realization. Candidate positions and reservoir selection use an independent
random stream. For \(m\) uniform candidates over length \(L\), \(b=1/L\).
Candidate mass is \(\phi(t)\sum_c|\beta_cG_c(t)\sigma_{s,c}(t)|/(mb)\),
where \(\phi(t)\) is the supplied light-fluence guide; escape
mass is \(\sum_c|\beta_cG_c(t_{end})|\). Selecting candidate \(i\) with
conditional probability \(p_i\) yields signed contribution
\(\beta G(t_i)\sigma_s(t_i)/(mbp_i)\). Escape divides by its discrete
probability. Emission uses an independent candidate stream and the same
construction; selected candidates reuse their original \(G\).

Homogeneous intervals analytically extend the random prefix from their start.
Their emission integral is analytic, with an RGB mixture of truncated
exponentials for scattering. Overlapping source-only grids use independent
exponential quadrature for emission. Deterministic prefix integrals are reused
across ordered candidate evaluations.

Conditional averaging over reservoir selection recovers the random quadrature
sum and endpoint value. Averaging positions integrates the interval, and
averaging \(\omega\) gives physical transmittance for an unbiased estimator.
Biased estimators retain their bias. `--volume-guide rrt` uses an independent
RRT function for proposal mass and the selected estimator for signed
contributions; proposal roulette is disabled to preserve support. The stored
denominator is the conditional selection denominator, not a marginal distance
PDF. This distance-sampling extension is separate from the cited transmittance
algorithms.

Both guide choices use the supplied light-fluence weights when selecting
scattering candidates. `--volume-guide-rate` scales the RRT guide's Poisson
rate, including when the contribution uses a series or marching estimator.

The C++ entry point is `volume/transmittance.hpp`. A `TransmittanceMethod`
selects the algorithm; construct it from `UrmWorkspace` for `urm` so its required
scratch buffers are explicit. `TransmittanceOptions` carries numerical options
and statistics unchanged through shadow connections and distance sampling.
