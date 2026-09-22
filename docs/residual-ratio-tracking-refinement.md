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

## Trilinear control implementation

Figure 13 of [Novak et al.](https://cs.dartmouth.edu/~wjarosz/publications/novak14residual.html)
compares constant, continuous trilinear, and discontinuous trilinear controls.
The paper describes the polynomial integration and shared-corner continuity,
but does not specify a reproducible corner-fitting procedure. Our choices are:

* `--volume-control constant`: the existing per-cell paper heuristic.
* `--volume-control trilinear-continuous`: sample density at shared cell corners.
  Adaptive cells merge only when their entire interpolation stencil is constant.
* `--volume-control trilinear-discontinuous`: independently fit each cell with a
  tensor-product, three-point Gauss approximation to its L2 projection. Restrict
  the fitted corner coefficients to the physical density range; this constrains
  the approximation, never the Monte Carlo contributions.

`--volume-control-resolution N` selects a power-of-two super-grid resolution
from 1 to 128; omission retains automatic resolution. Control values are shared
per density asset, then scaled per medium/channel at runtime. Constant-control
buffers are retained for minimum/average diagnostic modes. Startup metadata
reports the actual control and majorant storage and preparation duration.

Along a ray the trilinear field is cubic. Its optical depth is an exactly
integrated quartic, evaluated in local normalized coordinates. Analytic
attenuation remains interleaved with signed residual factors. The bound of
`density-control` is prepared at every integer stencil corner covering the
super-cell, including control extrapolation at fractional faces. The difference
is multi-affine within each source voxel, so these extrema enclose the residual
throughout the cell. Outward rounding includes a float-evaluation margin;
runtime violations are reported rather than repaired.

The functional sampler retains the full exponential-of-quartic transmittance.
Its within-piece proposal is an exponential with the same endpoint optical
depth; candidate weights use the actual polynomial transmittance. This proposal
does not replace the transport integrand. Homogeneous-source integrals under a
varying control use an independent unbiased quadrature node because the
exponential of a quartic has no elementary antiderivative. Constant-control
homogeneous-source integration remains analytic. This is Section 5.2 functional
sampling, not the control-only free-flight inversion proposed in Section 7.

`tools/benchmark_control_grid.py` scans all three controls with eight independent
seeds, separately calibrated query budgets, and an exact FP64 NanoVDB reference
for fixed orthographic rays. `tools/plot_control_grid.py` produces the control /
residual decomposition and relative MSE-times-query curves. Source data is the
available smoke plume, not the authors' unpublished production scene.
