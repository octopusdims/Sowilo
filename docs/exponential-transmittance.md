# Exponential-medium transmittance estimators

These estimators evaluate transmittance along a ray segment.

## Tracking

For extinction \(\sigma_t(x)\) on \([a,b]\), the target is
\(T=\exp(-\int_a^b\sigma_t(x)\,dx)\). All tracking modes use the same
piecewise spatial bounds and handle overlapping homogeneous regions
analytically.

| Mode | Per-segment estimator | Control and event rate |
| --- | --- | --- |
| `dt` | Product of Bernoulli survival events | Control zero, rate at least the local maximum extinction. |
| `rt` | \(\prod_i(1-\sigma_t(x_i)/\lambda)\) | Control zero, local majorant rate \(\lambda\). |
| `rdt` | \(e^{-cL}\) times Bernoulli tracking of \(\sigma_t-c\) | \(c\) is the conservative local lower bound; \(\lambda\ge\max(\sigma_t-c)\). |
| `rrt` | \(e^{-\int c}\prod_i(1-(\sigma_t(x_i)-c(x_i))/\lambda)\) | Constant or polynomial control; rate bounds absolute signed residual. |

RDT requires a nonnegative residual because it interprets residual over rate
as a Bernoulli probability. RRT with a minimum control remains distinct from RDT. The
per-channel RDT event survival probability is
\(1-(\sigma_t(x)-c)/\lambda\). For a constant control its scalar second
moment is \(E[\hat T^2]=T e^{-cL}\); this gives
\(\operatorname{Var}(\hat T)=T e^{-cL}-T^2\). The formula follows from
Poisson thinning and holds without assuming constant residual extinction.

Sources: [Novák et al. 2014](https://cs.dartmouth.edu/~wjarosz/publications/novak14residual.html),
[Kettunen et al. 2021, Section 2](https://arxiv.org/html/2102.10294v1).
