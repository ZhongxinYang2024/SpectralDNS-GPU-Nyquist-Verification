"""Fourier references, Nyquist probes, and conservation diagnostics."""

import csv
import importlib.util
import math
import sys
import time
from collections import defaultdict

import numpy as np
import torch

TARGET_SEED = 20260925
AMPLITUDE_E23 = 0.1
EPS = 1.0e-30

CONVOLUTION_CASE_SEEDS = {
    24: {
        "retained_multimode": 1318976504,
        "alias_x": 463296312,
        "alias_y": 2096198840,
        "alias_z": 228139469,
        "high_band_x": 3497675859,
        "high_band_y": 305558842,
        "high_band_z": 2278454790,
    },
    32: {
        "retained_multimode": 2626066204,
        "alias_x": 4122937293,
        "alias_y": 341342930,
        "alias_z": 2960029845,
        "high_band_x": 1515748391,
        "high_band_y": 3274834946,
        "high_band_z": 718654678,
    },
    64: {
        "retained_multimode": 2321693633,
        "alias_x": 452340270,
        "alias_y": 770694599,
        "alias_z": 2719647563,
        "high_band_x": 3309430723,
        "high_band_y": 1122923893,
        "high_band_z": 3545916378,
    },
}

DEALIAS_METHOD = "3_2"
RUN_MATRIX_E11 = [
    {"run_family": "manuscript_primary", "N": 128, "dt": 1.0e-3, "T": 2.0},
    {"run_family": "resolution_check", "N": 64, "dt": 1.0e-3, "T": 2.0},
    {"run_family": "timestep_coarse", "N": 64, "dt": 2.0e-3, "T": 0.5},
    {"run_family": "timestep_fine", "N": 64, "dt": 5.0e-4, "T": 0.5},
]

THRESHOLDS = {
    "e23_reference_relative_l2": 2.0e-5,
    "e23_reference_relative_linf": 5.0e-5,
    "divergence": 5.0e-6,
    "transfer": 5.0e-5,
    "negative_error": 1.0e-3,
    "negative_ratio": 100.0,
    "e23_candidate_original_away_l2": 2.0e-6,
    "nyquist_roundtrip": 5.0e-6,
    "nyquist_reference_l2": 2.0e-5,
    "nyquist_fraction": 1.0e-12,
    "original_negative_min": 1.0e-3,
    "original_negative_ratio": 100.0,
    "e11_energy_drift": 5.0e-5,
    "e11_helicity_drift": 5.0e-5,
    "e11_state_change": 1.0e-2,
    "e11_mean_mode": 1.0e-7,
}


def to_builtin(v):
    if isinstance(v, dict):
        return {str(k): to_builtin(x) for k, x in v.items()}
    if isinstance(v, list):
        return [to_builtin(x) for x in v]
    if isinstance(v, tuple):
        return [to_builtin(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (complex, np.complexfloating)):
        return {"real": float(np.real(v)), "imag": float(np.imag(v))}
    return v


def load_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class API:
    def __init__(self, root, nseq_name):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        self.root = root
        self.nseq = load_module(nseq_name, root / "NSeq.py")
        self.ts = load_module(f"{nseq_name}_TimeScheme", root / "src" / "TimeScheme.py")
        self.bc_mod = load_module(f"{nseq_name}_BC", root / "src" / "BC.py")
        self.ft = load_module(f"{nseq_name}_FT", root / "tools" / "FourierTransformation.py")
        self.Equation_NS3d = self.nseq.Equation_NS3d
        self.compute_nonlinearTerm = self.nseq.compute_nonlinearTerm
        self.apply_projection = self.nseq.apply_projection
        self.RK4 = self.ts.RK4
        self.BoundaryCondition = self.bc_mod.BoundaryCondition
        self.FFTfreq_torch_user = self.ft.FFTfreq_torch_user
        self.rFFTfreq_torch_user = self.ft.rFFTfreq_torch_user
        self.rFFT3d_torch_user = self.ft.rFFT3d_torch_user
        self.rIFFT3d_torch_user = self.ft.rIFFT3d_torch_user


def setup_grid(N, device, api):
    dl = 2.0 * math.pi / N
    kx = (2.0 * math.pi / dl) * api.FFTfreq_torch_user(N).to(device=device, dtype=torch.float32)
    ky = kx
    kz = (2.0 * math.pi / dl) * api.rFFTfreq_torch_user(N).to(device=device, dtype=torch.float32)
    KK = torch.stack(torch.meshgrid(kx, ky, kz, indexing="ij"), dim=0)
    K2 = (KK**2).sum(dim=0)
    K2_safe = K2.clone()
    K2_safe[K2_safe == 0] = 1.0
    return KK, K2, 1.0 / K2_safe


def dealias_vars(N, device, api):
    Np = int(N // 2) * 3
    dlp = 2.0 * math.pi / Np
    kp = (2.0 * math.pi / dlp) * api.FFTfreq_torch_user(Np).to(device=device, dtype=torch.float32)
    kzp = (2.0 * math.pi / dlp) * api.rFFTfreq_torch_user(Np).to(device=device, dtype=torch.float32)
    KKp = torch.stack(torch.meshgrid(kp, kp, kzp, indexing="ij"), dim=0)
    return {"Np": Np, "KKp": KKp, "pad_start": N // 2, "pad_end": -N // 2 + 1}


def kwargs_for(N, device, api):
    KK, K2, inv = setup_grid(N, device, api)
    return {
        "dealias_method": DEALIAS_METHOD,
        "dealias_var": dealias_vars(N, device, api),
        "nu": 0.0,
        "K2": K2,
        "KK": KK,
        "inv_K2_safe": inv,
        "IFforced": False,
        "ForcedConst": 0.0,
        "ForceLowerAtKc": 2.5,
    }, KK, K2, inv


def weights_np(N):
    w = np.ones((N, N, N // 2 + 1), dtype=np.float64)
    if N // 2 > 1:
        w[:, :, 1 : N // 2] = 2.0
    return w


def weights_torch(N, device):
    return torch.from_numpy(weights_np(N)).to(device=device, dtype=torch.float64)


def omega_hat(Uh, KK):
    cross_r = torch.cross(KK.unsqueeze(0), Uh.real, dim=1)
    cross_i = torch.cross(KK.unsqueeze(0), Uh.imag, dim=1)
    return -cross_i + 1j * cross_r


def weighted_norm(A, weights):
    amp2 = (A.real.double() ** 2 + A.imag.double() ** 2).sum(dim=1)
    return torch.sqrt(torch.sum(weights.unsqueeze(0) * amp2))


def rel_l2_torch(A, B, weights):
    return float((weighted_norm(A - B, weights) / (weighted_norm(B, weights) + EPS)).detach().cpu().item())


def rel_linf_torch(A, B):
    num = torch.max(torch.abs(A - B)).double()
    den = torch.max(torch.abs(B)).double()
    return float((num / (den + EPS)).detach().cpu().item())


def rfft_index(k, N):
    kx, ky, kz = (int(c) for c in k)
    if kz < 0 or kz > N // 2:
        return None
    return kx % N, ky % N, kz


def dict_to_uh(full, N, device):
    arr = np.zeros((1, 3, N, N, N // 2 + 1), dtype=np.complex64)
    for k, coeff in full.items():
        idx = rfft_index(k, N)
        if idx is not None:
            arr[0, :, idx[0], idx[1], idx[2]] = coeff.astype(np.complex64)
    return torch.from_numpy(arr).to(device)


def dict_to_rfft_np(full, N):
    arr = np.zeros((1, 3, N, N, N // 2 + 1), dtype=np.complex128)
    for k, coeff in full.items():
        idx = rfft_index(k, N)
        if idx is not None:
            arr[0, :, idx[0], idx[1], idx[2]] = coeff
    return arr


def weighted_l2_np(A, N):
    return float(np.sqrt(np.sum(weights_np(N)[None, None, ...] * np.abs(A) ** 2)))


def rel_l2_np(A, B, N):
    return weighted_l2_np(A - B, N) / (weighted_l2_np(B, N) + EPS)


def rel_linf_np(A, B):
    return float(np.max(np.abs(A - B)) / (np.max(np.abs(B)) + EPS))


def projection_np(v, k):
    kvec = np.asarray(k, dtype=np.float64)
    return v - kvec * (np.dot(kvec, v) / np.dot(kvec, kvec))


def e23_case_reps(N):
    a, m, h = math.floor(N / 6), math.floor(N / 3), N // 2 - 2
    return {
        "retained_multimode": {"reps": [(a, 1, 1), (a, -2, 1), (1, a, 2), (-2, a, 1)], "negative": False},
        "alias_x": {"reps": [(m, 1, 1), (m, 2, -1), (1, -2, 2)], "negative": True},
        "alias_y": {"reps": [(1, m, 1), (2, m, -1), (-2, 1, 2)], "negative": True},
        "alias_z": {"reps": [(1, 1, m), (2, -1, m), (-2, 2, 1)], "negative": True},
        "high_band_x": {"reps": [(h, 1, 1), (h - 1, 2, -1), (1, -2, 2)], "negative": True},
        "high_band_y": {"reps": [(1, h, 1), (2, h - 1, -1), (-2, 1, 2)], "negative": True},
        "high_band_z": {"reps": [(1, 1, h), (2, -1, h - 1), (-2, 2, 1)], "negative": True},
    }


def representative_key(k):
    k = tuple(int(x) for x in k)
    return min(k, tuple(-x for x in k))


def generate_e23_modes(seed, reps):
    rng = np.random.default_rng(seed)
    full = {}
    seen = set()
    for k in reps:
        key = representative_key(k)
        if key in seen:
            raise RuntimeError("duplicate representative")
        seen.add(key)
        a = rng.normal(size=3) + 1j * rng.normal(size=3)
        c = projection_np(a, k)
        c = c * (AMPLITUDE_E23 / np.linalg.norm(c))
        full[tuple(k)] = c.astype(np.complex128)
        full[tuple(-x for x in k)] = np.conjugate(c).astype(np.complex128)
    return full


def direct_reference(full, N):
    omega = {q: 1j * np.cross(np.asarray(q, dtype=np.float64), uq) for q, uq in full.items()}
    W = defaultdict(lambda: np.zeros(3, dtype=np.complex128))
    for p, up in full.items():
        for q, oq in omega.items():
            k = tuple(int(p[i] + q[i]) for i in range(3))
            W[k] += np.cross(up, oq)
    ref = {}
    for k, wk in W.items():
        if any(not (-N // 2 < int(c) < N // 2) for c in k):
            continue
        if any(abs(int(c)) == N // 2 for c in k):
            continue
        ref[k] = wk if k == (0, 0, 0) else projection_np(wk, k)
    return ref


def production_output(Uh, N, api, device):
    kwargs, _, _, _ = kwargs_for(N, device, api)
    eq = api.Equation_NS3d()
    bc = api.BoundaryCondition("None")
    with torch.no_grad():
        return eq.compute_residual(Uh, bc, **kwargs)


def naive_output(Uh, N, api, device):
    KK, _, inv = setup_grid(N, device, api)
    Oh = omega_hat(Uh, KK)
    U = api.rIFFT3d_torch_user(Uh)
    Om = api.rIFFT3d_torch_user(Oh)
    Wh = api.rFFT3d_torch_user(torch.cross(U, Om, dim=1))
    return api.apply_projection(Wh.real, KK, inv) + 1j * api.apply_projection(Wh.imag, KK, inv)


def transfer_metrics(Uh, R, KK, api, weights):
    U = api.rIFFT3d_torch_user(Uh.to(torch.complex64))
    Rp = api.rIFFT3d_torch_user(R.to(torch.complex64))
    Oh = omega_hat(Uh.to(torch.complex64), KK)
    Om = api.rIFFT3d_torch_user(Oh)
    edot = torch.mean(torch.sum(U.double() * Rp.double(), dim=1))
    hdot = torch.mean(torch.sum(Om.double() * Rp.double(), dim=1))
    urms = torch.sqrt(torch.mean(torch.sum(U.double() * U.double(), dim=1)))
    rrms = torch.sqrt(torch.mean(torch.sum(Rp.double() * Rp.double(), dim=1)))
    orms = torch.sqrt(torch.mean(torch.sum(Om.double() * Om.double(), dim=1)))
    e_phys = torch.abs(edot) / (urms * rrms + EPS)
    h_phys = torch.abs(hdot) / (orms * rrms + EPS)
    Uh128 = Uh.to(torch.complex128)
    R128 = R.to(torch.complex128)
    Oh128 = omega_hat(Uh128, KK.to(dtype=torch.float64))
    amp_u = torch.sum(weights.unsqueeze(0).unsqueeze(1) * (Uh128.real**2 + Uh128.imag**2))
    amp_r = torch.sum(weights.unsqueeze(0).unsqueeze(1) * (R128.real**2 + R128.imag**2))
    amp_o = torch.sum(weights.unsqueeze(0).unsqueeze(1) * (Oh128.real**2 + Oh128.imag**2))
    e_spec_num = torch.abs(torch.sum(weights.unsqueeze(0).unsqueeze(1) * torch.real(torch.conj(Uh128) * R128)))
    h_spec_num = torch.abs(torch.sum(weights.unsqueeze(0).unsqueeze(1) * torch.real(torch.conj(Oh128) * R128)))
    e_spec = e_spec_num / (torch.sqrt(amp_u) * torch.sqrt(amp_r) + EPS)
    h_spec = h_spec_num / (torch.sqrt(amp_o) * torch.sqrt(amp_r) + EPS)
    return {
        "energy_transfer_physical": float(e_phys.detach().cpu().item()),
        "helicity_transfer_physical": float(h_phys.detach().cpu().item()),
        "energy_transfer_spectral": float(e_spec.detach().cpu().item()),
        "helicity_transfer_spectral": float(h_spec.detach().cpu().item()),
        "energy_transfer_disagreement": float(torch.abs(e_phys - e_spec).detach().cpu().item()),
        "helicity_transfer_disagreement": float(torch.abs(h_phys - h_spec).detach().cpu().item()),
    }


def divergence(R, KK, K2, weights):
    kdot = torch.sum(KK.unsqueeze(0) * R, dim=1)
    amp2 = R.real.double() ** 2 + R.imag.double() ** 2
    num = torch.sqrt(torch.sum(weights.unsqueeze(0) * (kdot.real.double() ** 2 + kdot.imag.double() ** 2)))
    den = torch.sqrt(torch.sum(weights.unsqueeze(0).unsqueeze(1) * K2.double().unsqueeze(0).unsqueeze(1) * amp2))
    return float((num / (den + EPS)).detach().cpu().item())


def exact_plane_mask(N, device):
    mask = torch.ones((N, N, N // 2 + 1), dtype=torch.bool, device=device)
    mask[N // 2, :, :] = False
    mask[:, N // 2, :] = False
    mask[:, :, N // 2] = False
    return mask


def run_e23_gate(orig_api, cand_api, devices):
    rows = []
    for N, seeds in CONVOLUTION_CASE_SEEDS.items():
        for case_name, spec in e23_case_reps(N).items():
            full = generate_e23_modes(seeds[case_name], spec["reps"])
            ref = dict_to_rfft_np(direct_reference(full, N), N)
            for device in devices:
                Uh = dict_to_uh(full, N, device)
                weights = weights_torch(N, device)
                KK, K2, _ = setup_grid(N, device, cand_api)
                cand = production_output(Uh, N, cand_api, device)
                orig = production_output(Uh, N, orig_api, device)
                naive = naive_output(Uh, N, cand_api, device)
                cand_np = cand.detach().cpu().numpy().astype(np.complex128)
                naive_np = naive.detach().cpu().numpy().astype(np.complex128)
                rr_l2 = rel_l2_np(cand_np, ref, N)
                rr_linf = rel_linf_np(cand_np, ref)
                naive_l2 = rel_l2_np(naive_np, ref, N)
                ratio = naive_l2 / max(rr_l2, EPS)
                div = divergence(cand, KK, K2, weights)
                tr = transfer_metrics(Uh, cand, KK, cand_api, weights)
                mask = exact_plane_mask(N, device)[None, None]
                cand_away = (cand * mask).to(torch.complex128)
                orig_away = (orig * mask).to(torch.complex128)
                away_l2 = rel_l2_torch(cand_away, orig_away, weights)
                away_linf = rel_linf_torch(cand_away, orig_away)
                pass_candidate = (
                    rr_l2 <= THRESHOLDS["e23_reference_relative_l2"]
                    and rr_linf <= THRESHOLDS["e23_reference_relative_linf"]
                    and div <= THRESHOLDS["divergence"]
                    and tr["energy_transfer_physical"] <= THRESHOLDS["transfer"]
                    and tr["helicity_transfer_physical"] <= THRESHOLDS["transfer"]
                    and (not spec["negative"] or (naive_l2 >= THRESHOLDS["negative_error"] and ratio >= THRESHOLDS["negative_ratio"]))
                    and away_l2 <= THRESHOLDS["e23_candidate_original_away_l2"]
                )
                rows.append({
                    "gate": "B/F",
                    "case_id": f"{case_name}_N{N}_{DEALIAS_METHOD}_{device.type}",
                    "N": N,
                    "method": DEALIAS_METHOD,
                    "device": device.type,
                    "negative_required": spec["negative"],
                    "reference_relative_l2": rr_l2,
                    "reference_relative_linf": rr_linf,
                    "normalized_divergence": div,
                    "energy_transfer_normalized": tr["energy_transfer_physical"],
                    "helicity_transfer_normalized": tr["helicity_transfer_physical"],
                    "naive_reference_relative_l2": naive_l2,
                    "negative_control_error_ratio": ratio,
                    "candidate_original_3_2_away_relative_l2": away_l2,
                    "candidate_original_3_2_away_relative_linf": away_linf,
                    "pass": pass_candidate,
                    "status": "pass" if pass_candidate else "fail",
                })
    return rows


class C2CStrictOperator:
    def __init__(self, N, device):
        self.N = int(N)
        self.Np = int(N // 2) * 3
        self.device = device
        self.idx_neg = torch.tensor([0] + list(range(N - 1, 0, -1)), dtype=torch.long, device=device)
        self.KK_base, self.K2_base, self.inv_base = self._base_grid()
        self.KK_pad = self._pad_grid()
        self.embed_src, self.embed_dst = self._embed_indices()
        self.crop_dst, self.crop_src = self._crop_indices()

    def _signed(self, N):
        return torch.fft.fftfreq(N, device=self.device, dtype=torch.float64) * N

    def _base_grid(self):
        k = self._signed(self.N)
        kz = torch.fft.rfftfreq(self.N, device=self.device, dtype=torch.float64) * self.N
        KK = torch.stack(torch.meshgrid(k, k, kz, indexing="ij"), dim=0)
        K2 = (KK**2).sum(dim=0)
        inv = torch.zeros_like(K2)
        inv[K2 != 0] = 1.0 / K2[K2 != 0]
        return KK, K2, inv

    def _pad_grid(self):
        k = self._signed(self.Np)
        return torch.stack(torch.meshgrid(k, k, k, indexing="ij"), dim=0)

    def _embed_indices(self):
        src, dst = [], []
        N, Np = self.N, self.Np
        for ix in range(N):
            kx = ix if ix < N // 2 else ix - N
            if abs(kx) == N // 2:
                continue
            for iy in range(N):
                ky = iy if iy < N // 2 else iy - N
                if abs(ky) == N // 2:
                    continue
                for iz in range(N):
                    kz = iz if iz < N // 2 else iz - N
                    if abs(kz) == N // 2:
                        continue
                    src.append((ix, iy, iz))
                    dst.append((kx % Np, ky % Np, kz % Np))
        return tuple(torch.tensor([x[i] for x in src], device=self.device, dtype=torch.long) for i in range(3)), tuple(torch.tensor([x[i] for x in dst], device=self.device, dtype=torch.long) for i in range(3))

    def _crop_indices(self):
        dst, src = [], []
        N, Np = self.N, self.Np
        for ix in range(N):
            kx = ix if ix < N // 2 else ix - N
            if abs(kx) == N // 2:
                continue
            for iy in range(N):
                ky = iy if iy < N // 2 else iy - N
                if abs(ky) == N // 2:
                    continue
                for iz in range(N // 2 + 1):
                    if iz == N // 2:
                        continue
                    dst.append((ix, iy, iz))
                    src.append((kx % Np, ky % Np, iz % Np))
        return tuple(torch.tensor([x[i] for x in dst], device=self.device, dtype=torch.long) for i in range(3)), tuple(torch.tensor([x[i] for x in src], device=self.device, dtype=torch.long) for i in range(3))

    def rfft_to_full(self, Uh):
        N = self.N
        full = torch.zeros((Uh.shape[0], 3, N, N, N), dtype=torch.complex128, device=Uh.device)
        A = Uh.to(torch.complex128)
        full[..., : N // 2 + 1] = A
        neg = A.index_select(2, self.idx_neg).index_select(3, self.idx_neg)
        for kz in range(1, N // 2):
            full[..., N - kz] = torch.conj(neg[..., kz])
        return full

    def __call__(self, Uh):
        full = self.rfft_to_full(Uh)
        pad = torch.zeros((Uh.shape[0], 3, self.Np, self.Np, self.Np), dtype=torch.complex128, device=Uh.device)
        sx, sy, sz = self.embed_src
        dx, dy, dz = self.embed_dst
        pad[:, :, dx, dy, dz] = full[:, :, sx, sy, sz]
        omega = 1j * torch.cross(self.KK_pad.to(torch.complex128).unsqueeze(0), pad, dim=1)
        U = torch.fft.ifftn(pad, dim=(-3, -2, -1), norm="forward")
        Om = torch.fft.ifftn(omega, dim=(-3, -2, -1), norm="forward")
        Wh_pad = torch.fft.fftn(torch.cross(U, Om, dim=1), dim=(-3, -2, -1), norm="forward")
        Wh = torch.zeros((Uh.shape[0], 3, self.N, self.N, self.N // 2 + 1), dtype=torch.complex128, device=Uh.device)
        dx, dy, dz = self.crop_dst
        sx, sy, sz = self.crop_src
        Wh[:, :, dx, dy, dz] = Wh_pad[:, :, sx, sy, sz]
        KKc = self.KK_base.to(torch.complex128)
        kdot = torch.sum(KKc.unsqueeze(0) * Wh, dim=1)
        Wh = Wh - KKc.unsqueeze(0) * kdot.unsqueeze(1) * self.inv_base.to(torch.complex128).unsqueeze(0)
        Wh[..., 0, 0, 0] = 0
        return Wh


def roundtrip_error(A, api, weights):
    rt = api.rFFT3d_torch_user(api.rIFFT3d_torch_user(A.to(torch.complex64))).to(A.dtype)
    return rel_l2_torch(rt, A, weights)


def hermitian_errors(A, N, kz):
    idx = torch.tensor([0] + list(range(N - 1, 0, -1)), dtype=torch.long, device=A.device)
    p = A[..., kz]
    partner = torch.conj(p.index_select(2, idx).index_select(3, idx))
    diff = p - partner
    num = torch.sqrt(torch.sum(diff.real.double() ** 2 + diff.imag.double() ** 2))
    den = torch.sqrt(torch.sum(p.real.double() ** 2 + p.imag.double() ** 2))
    return float((num / (den + EPS)).detach().cpu().item()), float(torch.max(torch.abs(diff)).double().detach().cpu().item())


def nyquist_fractions(A, N, weights):
    amp2 = (A.real.double() ** 2 + A.imag.double() ** 2).sum(dim=1)
    weighted = weights.unsqueeze(0) * amp2
    total = torch.sum(weighted) + EPS
    ix = N // 2
    mask = torch.zeros((N, N, N // 2 + 1), dtype=torch.bool, device=A.device)
    mask[ix, :, :] = True
    mask[:, ix, :] = True
    mask[:, :, ix] = True
    return {
        "fraction_kx": float((torch.sum(weighted[:, ix, :, :]) / total).detach().cpu().item()),
        "fraction_ky": float((torch.sum(weighted[:, :, ix, :]) / total).detach().cpu().item()),
        "fraction_kz": float((torch.sum(weighted[:, :, :, ix]) / total).detach().cpu().item()),
        "fraction_union": float((torch.sum(weighted * mask.unsqueeze(0)) / total).detach().cpu().item()),
    }


def div_free_coeff(k, rng, amp=0.08):
    a = rng.normal(size=3) + 1j * rng.normal(size=3)
    c = projection_np(a, k)
    return (amp * c / np.linalg.norm(c)).astype(np.complex128)


def targeted_field(N, axis, device):
    half = N // 2
    if axis == "x":
        p, q, extra = (half // 2 - 1, 1, 0), (half // 2 + 1, -1, 0), (2, 3, 1)
    elif axis == "y":
        p, q, extra = (1, half // 2 - 1, 0), (-1, half // 2 + 1, 0), (3, 2, 1)
    else:
        p, q, extra = (1, 0, half // 2 - 1), (-1, 0, half // 2 + 1), (2, 1, 3)
    rng = np.random.default_rng(TARGET_SEED + 1000 * N + {"x": 1, "y": 2, "z": 3}[axis])
    full = {}
    for k in [p, q, extra]:
        c = div_free_coeff(k, rng)
        full[k] = c
        full[tuple(-x for x in k)] = np.conjugate(c)
    return dict_to_uh(full, N, device)


def boundary_row(case_id, N, axis, label, Uh, R, ref, api, KK, K2, weights):
    h0, _ = hermitian_errors(R, N, 0)
    hny, _ = hermitian_errors(R, N, N // 2)
    fr = nyquist_fractions(R, N, weights)
    row = {
        "case_id": case_id,
        "N": N,
        "axis": axis,
        "operator": label,
        "roundtrip_relative_l2": roundtrip_error(R, api, weights),
        "hermitian_kz0_relative_l2": h0,
        "hermitian_kzNy_relative_l2": hny,
        "normalized_divergence": divergence(R, KK, K2, weights),
        "reference_relative_l2": rel_l2_torch(R.to(torch.complex128), ref.to(torch.complex128), weights),
        "nyquist_fraction_kx": fr["fraction_kx"],
        "nyquist_fraction_ky": fr["fraction_ky"],
        "nyquist_fraction_kz": fr["fraction_kz"],
        "nyquist_fraction_union": fr["fraction_union"],
        "finite": bool(torch.isfinite(R.real).all().item() and torch.isfinite(R.imag).all().item()),
    }
    if label == "candidate_3_2":
        row["pass"] = (
            row["roundtrip_relative_l2"] <= THRESHOLDS["nyquist_roundtrip"]
            and row["hermitian_kz0_relative_l2"] <= THRESHOLDS["nyquist_roundtrip"]
            and row["hermitian_kzNy_relative_l2"] <= THRESHOLDS["nyquist_roundtrip"]
            and row["normalized_divergence"] <= THRESHOLDS["divergence"]
            and row["reference_relative_l2"] <= THRESHOLDS["nyquist_reference_l2"]
            and row["nyquist_fraction_kx"] <= THRESHOLDS["nyquist_fraction"]
            and row["nyquist_fraction_ky"] <= THRESHOLDS["nyquist_fraction"]
            and row["nyquist_fraction_kz"] <= THRESHOLDS["nyquist_fraction"]
            and row["finite"]
        )
    else:
        row["pass"] = True
    row["status"] = "pass" if row["pass"] else "fail"
    return row


def run_boundary_gate(orig_api, cand_api, device):
    rows = []
    strict = {N: C2CStrictOperator(N, device) for N in [32, 64, 128]}
    for N in [32, 64, 128]:
        KK, K2, _ = setup_grid(N, device, cand_api)
        weights = weights_torch(N, device)
        for axis in ["x", "y", "z"]:
            Uh = targeted_field(N, axis, device)
            ref = strict[N](Uh)
            cand = production_output(Uh, N, cand_api, device)
            orig = production_output(Uh, N, orig_api, device)
            crow = boundary_row(f"N{N}_target_{axis}", N, axis, "candidate_3_2", Uh, cand, ref, cand_api, KK, K2, weights)
            orow = boundary_row(f"N{N}_target_{axis}", N, axis, "original_negative_control_3_2", Uh, orig, ref, cand_api, KK, K2, weights)
            if axis == "z":
                orow["original_candidate_roundtrip_error_ratio"] = orow["roundtrip_relative_l2"] / max(crow["roundtrip_relative_l2"], EPS)
                orow["original_candidate_reference_error_ratio"] = orow["reference_relative_l2"] / max(crow["reference_relative_l2"], EPS)
                orow["negative_control_pass"] = (
                    orow["roundtrip_relative_l2"] >= THRESHOLDS["original_negative_min"]
                    and orow["original_candidate_roundtrip_error_ratio"] >= THRESHOLDS["original_negative_ratio"]
                    and orow["reference_relative_l2"] >= THRESHOLDS["original_negative_min"]
                    and orow["original_candidate_reference_error_ratio"] >= THRESHOLDS["original_negative_ratio"]
                )
            else:
                orow["negative_control_pass"] = True
            rows.extend([crow, orow])
    return rows


def load_e11_initial(e11_root, N, device):
    data = np.load(e11_root / "initial_condition_spectrum.npz")
    return torch.from_numpy(data[f"Uh_N{N}"].astype(np.complex64)).to(device)


def state_diag(Uh, Uh0, KK, K2, weights, E0, H0):
    amp2 = Uh.real.double() ** 2 + Uh.imag.double() ** 2
    E = 0.5 * torch.sum(weights.unsqueeze(0).unsqueeze(1) * amp2)
    Oh = omega_hat(Uh, KK)
    H = torch.sum(weights.unsqueeze(0).unsqueeze(1) * torch.real(torch.conj(Uh.to(torch.complex128)) * Oh.to(torch.complex128)))
    kdot = torch.sum(KK.unsqueeze(0) * Uh, dim=1)
    div_num = torch.sqrt(torch.sum(weights.unsqueeze(0) * (kdot.real.double() ** 2 + kdot.imag.double() ** 2)))
    div_den = torch.sqrt(torch.sum(weights.unsqueeze(0).unsqueeze(1) * K2.double().unsqueeze(0).unsqueeze(1) * amp2))
    diff = weighted_norm(Uh - Uh0, weights)
    base = weighted_norm(Uh0, weights)
    mean_abs = torch.max(torch.abs(Uh[..., 0, 0, 0])).double()
    return {
        "E": float(E.detach().cpu().item()),
        "H": float(H.detach().cpu().item()),
        "relative_E_drift": float(((E - E0) / (E0 + EPS)).detach().cpu().item()),
        "relative_H_drift": float(((H - H0) / (H0 + EPS)).detach().cpu().item()),
        "normalized_divergence": float((div_num / (div_den + EPS)).detach().cpu().item()),
        "state_change_ratio": float((diff / (base + EPS)).detach().cpu().item()),
        "mean_mode_abs": float(mean_abs.detach().cpu().item()),
        "finite": bool(torch.isfinite(Uh.real).all().item() and torch.isfinite(Uh.imag).all().item()),
    }


def run_conservation_gate(api, e11_root, device, rec_log, *, run_matrix=RUN_MATRIX_E11):
    ts_rows, summary_rows = [], []
    for run in run_matrix:
        N, dt, T = int(run["N"]), float(run["dt"]), float(run["T"])
        steps = int(round(T / dt))
        run_id = f"{run['run_family']}_{DEALIAS_METHOD}_N{N}_dt{dt:g}_T{T:g}"
        rec_log(f"Conservation run {run_id}")
        Uh = load_e11_initial(e11_root, N, device)
        Uh0 = Uh.clone()
        kwargs, KK, K2, _ = kwargs_for(N, device, api)
        weights = weights_torch(N, device)
        init = state_diag(Uh, Uh0, KK, K2, weights, 0.0, 1.0)
        E0, H0 = init["E"], init["H"]
        eq, bc, rk4 = api.Equation_NS3d(), api.BoundaryCondition("None"), api.RK4(dt)
        start = time.perf_counter()
        completed = 0
        with torch.no_grad():
            for step in range(steps + 1):
                diag = state_diag(Uh, Uh0, KK, K2, weights, E0, H0)
                transfer = {"energy_transfer_physical": "", "helicity_transfer_physical": ""}
                if step % 10 == 0 or step == steps:
                    R = eq.compute_residual(Uh, bc, **kwargs)
                    transfer = transfer_metrics(Uh, R, KK, api, weights)
                ts_rows.append({
                    "run_id": run_id, "run_family": run["run_family"], "method": DEALIAS_METHOD, "device": device.type,
                    "N": N, "dt": dt, "T": T, "step": step, "time": step * dt, **diag, **transfer,
                    "status": "pass" if diag["finite"] else "fail",
                })
                completed = step
                if step == steps or not diag["finite"]:
                    break
                Uh = rk4.step(Uh, eq, bc, **kwargs)
        elapsed = time.perf_counter() - start
        rows = [r for r in ts_rows if r["run_id"] == run_id]
        Ed = np.asarray([abs(float(r["relative_E_drift"])) for r in rows])
        Hd = np.asarray([abs(float(r["relative_H_drift"])) for r in rows])
        Div = np.asarray([float(r["normalized_divergence"]) for r in rows])
        Mean = np.asarray([float(r["mean_mode_abs"]) for r in rows])
        State = np.asarray([float(r["state_change_ratio"]) for r in rows])
        Et = np.asarray([float(r["energy_transfer_physical"]) for r in rows if r["energy_transfer_physical"] != ""])
        Ht = np.asarray([float(r["helicity_transfer_physical"]) for r in rows if r["helicity_transfer_physical"] != ""])
        pass_run = (
            Ed.max() <= THRESHOLDS["e11_energy_drift"]
            and Hd.max() <= THRESHOLDS["e11_helicity_drift"]
            and Div.max() <= THRESHOLDS["divergence"]
            and Et.max() <= THRESHOLDS["transfer"]
            and Ht.max() <= THRESHOLDS["transfer"]
            and State[-1] >= THRESHOLDS["e11_state_change"]
            and Mean.max() <= THRESHOLDS["e11_mean_mode"]
            and completed == steps
            and all(bool(r["finite"]) for r in rows)
        )
        summary_rows.append({
            "run_id": run_id, "run_family": run["run_family"], "method": DEALIAS_METHOD, "device": device.type,
            "N": N, "dt": dt, "T": T, "max_abs_relative_E_drift": float(Ed.max()),
            "final_abs_relative_E_drift": float(Ed[-1]), "max_abs_relative_H_drift": float(Hd.max()),
            "final_abs_relative_H_drift": float(Hd[-1]), "max_normalized_divergence": float(Div.max()),
            "max_energy_rhs_transfer": float(Et.max()), "max_helicity_rhs_transfer": float(Ht.max()),
            "final_state_change_ratio": float(State[-1]), "max_mean_mode_abs": float(Mean.max()),
            "elapsed_seconds": elapsed, "completed_steps": completed, "required_steps": steps,
            "pass": pass_run, "status": "pass" if pass_run else "fail",
            "resolution_warning": True,
        })
    return ts_rows, summary_rows


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
