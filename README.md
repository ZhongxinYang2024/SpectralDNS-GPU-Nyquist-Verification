# SpectralDNS-GPU Nyquist Verification

This project reproduces a defect in the real-FFT implementation of 3/2-padding dealiasing and verifies the correction. 
It includes 
+ the original and repaired 3/2-padding solver extracts
+ the patch between them
+ deterministic inputs
+ independent numerical references
+ the test runner
+ the raw results. 

The tests run locally with Python, NumPy, and PyTorch.

## Expected results

| Check | Original implementation | Repaired implementation |
| --- | --- | --- |
| Dealiased nonlinear term vs. Fourier convolution reference | 42/42 CPU/CUDA records passed. Maximum relative L₂ error 6.39 × 10⁻⁷. | 42/42 CPU/CUDA records passed. Maximum relative L₂ error 6.38 × 10⁻⁷. |
| Nyquist-plane exclusion in 3/2 dealiasing | All three z-targeted cases exposed the defect. The CUDA round-trip errors were 2.42%–5.10%. | 9/9 cases passed. The excluded-plane residual was zero. |
| Inviscid energy and helicity conservation | Maximum relative drifts of 2.99 × 10⁻³ in energy and 5.04 × 10⁻³ in helicity. | Maximum relative drifts of 9.34 × 10⁻⁸ in energy and 1.34 × 10⁻⁷ in helicity. |

The original variant is a negative control. 
A successful full reproduction detects the original conservation failure and verifies the repaired variant against the same criteria.

## Run the checks

The recorded GPU results used Python 3.11.13, NumPy 1.26.4, and PyTorch 2.13.0+cu126 on an NVIDIA GeForce RTX 4070 SUPER. Run the commands below from this directory in a Python 3.11 environment.

**CPU module checks**

```sh
python -m pip install -r requirements.txt
python -B -u run_checks.py --device cpu --modules-only --output reproduced-modules
```

This runs 21 nonlinear-term reference cases and nine Nyquist-plane cases per implementation on CPU. The full CUDA command runs the 21 reference cases on each device, for 42 records per implementation.

**Full GPU reproduction**

```sh
python -m pip install torch==2.13.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -B -u run_checks.py --device cuda --output reproduced
```

The CUDA command requires a compatible NVIDIA driver. It runs the nonlinear-term reference cases on CPU and CUDA, and uses CUDA for the two 2,000-step trajectories and the Nyquist-plane checks. For the full suite on CPU, use `--device cpu` without `--modules-only`. Optional `--stage original` and `--stage repaired` arguments select one source variant. The repaired stage includes the comparison against the original variant on the targeted fixtures. Use a new output directory for each repeat.

A complete run returns exit code zero when it observes the expected outcome for each variant. The `reproduction_pass` field in the generated JSON records that result.
At the end of the run, the script prints Table R1 and saves the same table as `table_r1.md` in the output directory. The table uses the measurements from that run. With `--modules-only`, the conservation cells read **Not run**. With `--stage repaired`, the Nyquist row still includes the original negative control.

## Numerical protocol

The solver advances the three-dimensional incompressible equations in a periodic box of side length $2\pi$. Spatial derivatives use Fourier multipliers, and the nonlinear operator evaluates the projected Lamb vector $\mathbf{u}\times\boldsymbol{\omega}$, where $\boldsymbol{\omega}=\nabla\times\mathbf{u}$. The base mesh has $N^3$ points. The 3/2 method evaluates the product on a padded grid with $3N/2$ points per direction.

1. **Dealiased nonlinear term vs. Fourier convolution reference.** At each of $N=24,32,64$, seven sparse, divergence-free inputs exercise ordinary, alias-sensitive, and near-cutoff mode interactions. The [complex128 reference](scripts/verification.py) sums Fourier-mode interactions and projects the result. Both the inputs and reference outputs exclude exact Nyquist modes. The relative $L_2$ and $L_\infty$ limits are $2\times10^{-5}$ and $5\times10^{-5}$. The CSV records the normalized divergence, energy and helicity transfers, and the no-dealiasing control. The runner also checks agreement between the original and repaired operators away from the affected plane.
2. **Nyquist-plane exclusion in 3/2 dealiasing.** One fixture targets each coordinate direction at $N=32,64,128$. The reference uses a full complex transform with explicit exclusion of the exact Nyquist planes. The repaired implementation must meet the $5\times10^{-6}$ limits on the FFT round-trip, Hermitian, and divergence diagnostics, the $2\times10^{-5}$ relative $L_2$ reference limit, and the $10^{-12}$ limit on the fraction of the squared residual norm on each excluded plane. The original z cases must exhibit the expected defect. In the archived CSV, use `negative_control_pass` on those rows. The original rows' `pass` field is a legacy placeholder.
3. **Inviscid energy and helicity conservation.** Both implementations use the same [helical initial spectrum](inputs/initial_condition_spectrum.npz) with initial energy 0.5 and helicity approximately 2.6374. The [mode list](inputs/initial_condition_modes.csv) and [normalization record](inputs/initial_condition_summary.json) accompany it. With viscosity and forcing zero, the runner advances both versions on a $128^3$ grid to $T=2$ with RK4 and $\Delta t=10^{-3}$. For $I=E$ or $H$, the relative drift is $(I(t)-I(0))/I(0)$. The maximum absolute relative drift of each invariant must be at most $5\times10^{-5}$ for the repaired variant. The run also checks divergence, instantaneous transfer, finite values, trajectory evolution, and zero mean. The trajectory is a conservation test. Its resolution warning cautions against interpreting it as a resolved turbulence calculation.
