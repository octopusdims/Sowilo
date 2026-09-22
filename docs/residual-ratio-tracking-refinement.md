# Functional sampling refinement

This extends [functional scattering](residual-ratio-tracking-scattering.md).
The authors' numerical distance PDF is unpublished.

## Weight diagnosis

For constant extinction `mu`, control `c`, positive residual `d=mu-c`, and
Poisson rate `lambda>d`, a realized guide over distance `D` is
`G=exp(-c*D)*(1-d/lambda)^N`, where `N~Poisson(lambda*D)`.
The Poisson generating function gives

```
E[G^2] = T^2 * exp(D*d^2/lambda)
E[1/G] = (1/T) * exp(D*d^2/(lambda-d))
```

Thus dividing an independent RT/DT estimate by a small stochastic guide can
have very large second moments even when the guide is unbiased. RRT reuses
the guide, but the sampled scattering-plus-escape normalization is itself
random. Repeated bounces compound that variation. This is a concrete mechanism,
not a proof that every observed outlier has this single cause.

`--volume-guide-rate N` multiplies the valid guide Poisson rate;
`--volume-quadrature N` draws N nodes per functional piece. Both default to 1.
No weight clipping, event cap, alternate PDF, or rejected outlier is used.
The selected scattering denominator includes `N*b*p`, where b is the node's
within-piece density and p its resampling probability. These are joint
quadrature/resampling weights, not a marginal distance PDF for distance MIS.
