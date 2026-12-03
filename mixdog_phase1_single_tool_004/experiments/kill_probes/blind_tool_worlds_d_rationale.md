# Sealed design rationale

Each lifetime draws one of four families uniformly, then a shared center uniformly
from [0.35, 0.65]. Its 22 parameters are independent uniform draws within 0.1
of that center. Thus the lifetime fixes a distribution over operations rather
than a single operation.

For inputs x, y in [0, 1], every operation is 0.1 + 0.45x + 0.35g:

- **quadratic:** g = p x² + (1-p)y². Smooth convex curvature is shared across
  both coordinates, with the balance varying by operation.
- **exponential:** g = 0.7 expm1((1+3p)x)/expm1(1+3p) + 0.3y.
  Smooth exponential curvature varies in strength.
- **hinge:** g = 0.7 max(x-p, 0)/(1-p) + 0.3y. A moving threshold
  creates a slope change.
- **maximum:** g = max(x, py). A moving diagonal boundary switches which
  coordinate controls the nonlinear term.

All nonlinear terms lie in [0, 1] and are nondecreasing in x. Consequently
outputs lie in [0.1, 0.9]. On the specified grid, covariance between x and g
is nonnegative, so the output standard deviation is at least 0.45 times the
grid standard deviation of x, approximately 0.134. The nonzero curvature or
interior slope change makes each operation non-affine. The two smooth and two
piecewise families provide different qualitative structures without noise or
high-frequency behavior.
