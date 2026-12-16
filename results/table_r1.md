Table R1. Verification results for the 3/2-padding case study.

| Check | Original implementation | Repaired implementation |
| --- | --- | --- |
| Dealiased nonlinear term vs. Fourier convolution reference | 42/42 passed. Max. relative L2 error: 6.39e-07. | 42/42 passed. Max. relative L2 error: 6.38e-07. |
| Nyquist-plane exclusion in 3/2 dealiasing | 3/3 z-targeted cases exposed the defect. | 9/9 passed. Max. excluded-plane residual fraction: 0. |
| Inviscid energy and helicity conservation | Failed. Max. relative drift: energy 2.99e-03, helicity 5.04e-03. | Passed. Max. relative drift: energy 9.34e-08, helicity 1.34e-07. |

Nonlinear-term reference tolerance (relative L2): 2e-05.
Conservation run: 128^3 grid, dt=0.001, T=2, RK4 on cuda. Drift tolerances: energy 5e-05, helicity 5e-05.
