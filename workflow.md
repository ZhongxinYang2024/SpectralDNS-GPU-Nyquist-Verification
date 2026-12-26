# Development record: the SpectralDNS-GPU Nyquist repair

This record follows the AI-assisted development of the 3/2-padding nonlinear operator in SpectralDNS-GPU from the initial implementation request through diagnosis, revision, and acceptance. 
The two example messages reconstruct the numerical task and the diagnostic feedback supplied after testing. 
The linked source extracts, patch, and measurements let readers inspect the changes and rerun the checks.

## 1. Specify the task and obtain the first implementation

The researcher asked the LLM to implement the 3/2-padding method for the projected nonlinear term. 
The task specified the base and padded grids, the layout and normalization of the real FFT, and the interface of the nonlinear operator.

**Initial request**

> Implement 3/2-padding dealiasing in the PyTorch nonlinear operator. On a triply periodic domain, embed the Fourier velocity coefficients from the base grid in a grid padded by a factor of 3/2 in each direction, evaluate the nonlinear product u × ω there, and truncate the result to the base grid before applying the solenoidal projection. Follow the solver’s real-FFT storage layout, Fourier indexing conventions, and transform normalization. Preserve the existing nonlinear-operator interface.

The resulting [initial implementation](solver/original/NSeq.py) is the starting point for the tests below.

## 2. Run the initial checks and integrate the candidate

The researcher checked the interface and algebraic properties, then compared the nonlinear residual with an independent Fourier convolution at N = 24, 32, and 64. The inputs exercised ordinary, alias-sensitive, and near-cutoff interactions, with exact Nyquist modes excluded from these fixtures. The [archived convolution results](results/original/direct_convolution.csv) contain 42 passing CPU and CUDA records and a maximum relative L₂ error of 6.39 × 10⁻⁷ against a 2 × 10⁻⁵ limit. These checks supported proceeding to a solver-level test.

## 3. Investigate the solver-level failure

In the development session, the researcher ran an inviscid, unforced calculation in four configurations. The original 3/2-padding implementation failed the energy and helicity conservation checks in all four. Reducing the time step from 0.002 to 0.0005 at N = 64 and T = 0.5 did not materially reduce the drift, so the investigation turned to the spatial operator.

Using the numerical test results supplied by the researcher, the LLM inspected the implementation and identified that padding and truncation excluded the exact x and y Nyquist planes but retained the z plane. This inconsistency violated the required conjugate symmetry and produced spurious transfers. The follow-up [CPU diagnostics](results/nyquist_boundary_cpu_crosscheck.csv) illustrate the difference. At N = 32, the original x- and y-targeted cases had FFT round-trip errors of about 2.1 × 10⁻⁷, while the z-targeted case had an error of about 4.93%. The [CUDA comparison](results/repaired/nyquist_boundary.csv) records both versions at all three resolutions.

## 4. Diagnosis feedback and revision request

The researcher supplied the passing module-test results and the failing conservation-test results to the LLM. The feedback reported the numerical observations; the LLM identified the indexing inconsistency and proposed the correction.

**Diagnostic feedback**

> For the initial 3/2-padding candidate, the nonlinear residual agrees with direct Fourier convolution on inputs that exclude exact Nyquist modes. In the inviscid, unforced solver runs, energy and helicity drift exceeded the conservation tolerance and persisted when the time step was reduced. Please investigate the cause using these results and the current implementation, and revise the code while preserving the nonlinear-operator interface.

The LLM identified the inconsistent treatment of the exact Nyquist planes and proposed excluding them consistently in both padding and truncation. The [revised implementation](solver/repaired/NSeq.py) uses the same z slice in both directions of the transfer between grids. The [patch](nyquist_fix.patch) shows the precise change. In both padding and truncation, the z slice ends at N/2, exclusive, leaving the exact z Nyquist plane zero.

## 5. Add regression checks, rerun the tests, and decide on acceptance

After identifying the missing case, the researcher added nine tests targeting x, y, and z at N = 32, 64, and 128. The tests check FFT round-trip consistency, Hermitian symmetry, divergence, agreement with a reference, and zero residual on excluded planes. These tests became part of the acceptance criteria for later implementations.

The archived [before-and-after results](results/table_r1.md) include the primary conservation run at 128³, with RK4, Δt = 10⁻³, and T = 2. The same inviscid energy and helicity threshold of 5 × 10⁻⁵ applies to both versions.

| Check | Initial implementation | Revised implementation |
| --- | --- | --- |
| Dealiased nonlinear term vs. Fourier convolution reference | 42/42 passed | 42/42 passed |
| Nyquist-plane exclusion in 3/2 dealiasing | Failed all three z-targeted cases | 9/9 passed |
| Maximum relative energy drift | 2.99 × 10⁻³ | 9.34 × 10⁻⁸ |
| Maximum relative helicity drift | 5.04 × 10⁻³ | 1.34 × 10⁻⁷ |

The researcher accepted the revised operator after it passed the initial, targeted, and solver-level checks. The [verification summary](results/repaired/summary.json) records the measured results and acceptance outcome. The [reproduction instructions](README.md#run-the-checks) explain how to rerun the archived checks. The [prompt templates](prompt_templates.md) provide reusable forms of the two prompts above.
