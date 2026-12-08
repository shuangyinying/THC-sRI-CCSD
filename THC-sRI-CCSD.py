# =====================================================================
# THC-sRI-CCSD program: sRI + THC.
# =====================================================================

import time
import numpy as np
import torch
from pyscf import gto, scf, df, tdscf, lib, symm
import warnings
from dataclasses import dataclass, replace

import os
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh

# silence PyTorch's optional TF32 performance hint
warnings.filterwarnings(
    "ignore",
    message = r"TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled.*",
    category = UserWarning,
)

# Silence PySCF's unavailable OpenMP thread-setting warning.
warnings.filterwarnings(
    "ignore",
    message = r"OpenMP is not available\. Setting omp_threads to \d+ has no effects\.",
    category = UserWarning,
    module = r"pyscf\.lib\.misc",
)

# check numpy version to avoid incompatible binary extensions
numpy_version = tuple(map(int, np.__version__.split(".")[:2]))
if numpy_version >= (2, 0):
    print(
        "\n Warning: NumPy >= 2.0 detected. "
        "Some PyTorch/PySCF compiled extensions may be incompatible. "
        "Consider installing numpy < 2.0.",
        flush = True
    )

# set output format
np.set_printoptions(precision = 4, linewidth = 200, suppress = False, threshold = np.inf)
torch.set_printoptions(precision = 4, linewidth = 200, sci_mode = True, threshold = np.inf)

# =====================================================================
# THC-sRI-CCSD input dataclass: everything the calculation needs as an
# input, i.e. the molecular geometry/basis, the convergence settings
# and the THC/sRI parameters
# =====================================================================

@dataclass
class CCSDInput:
    # --- molecular input ---
    atom: str
    basis: str = 'sto-3g'
    aux_basis: str = 'cc-pvdz-ri'
    unit: str = 'Angstrom'
    symmetry: bool = True
    verbose: int = 0

    # --- frozen core ---
    auto_frozen_core: bool = False

    # --- THC / sRI ---
    rcond_g: float = 1.0e-6

    ntheta: int = 1000
    seed_index: int = 0
    tau_dec: float = 0.0

    # --- block ---
    vir_block: int = None
    occ_block: int = None
    aux_block: int = None

    # --- DIIS ---
    flag_diis: bool = True
    diis_max_count: int = 6
    diis_factor: float = 0.1

    # --- SCF convergence ---
    scf_conv_tol: float = 1.0e-6
    hf_threads: int = 8

    # --- ground state ---
    maxiter: int = 100
    e_convergence: float = 1.0e-5
    r_convergence: float = 1.0e-5

    # --- excited states ---
    nroot: int = 0
    singlet: bool = False
    triplet: bool = False
    flag_cis: str = 'pyscf'
    cis_self_nmo: int = 100
    holdout_tol: float = 0.02
    flag_davidson: bool = True

    # --- Lagrangian multiplier and analytic gradient ---
    flag_lambda: bool = False
    flag_gradient: bool = False

    # --- CCSD(T) ---
    flag_ccsd_t: bool = False

    # --- platform / debugging ---
    dtype: torch.dtype = torch.float32
    dtype2: torch.dtype = torch.float64
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_print: int = 0
    m_debug: int = 0
    cpu_offload: bool = True
    use_compile: bool = True        # torch.compile the update_t2/update_r2 chunk bodies (inductor -> Triton on CUDA); no-op on CPU
    compile_min_ninterp: int = 1000 # skip torch.compile below this rank (measured: eager wins at ninterp 692, compile wins at 1383)
    ninterp_block: int = 0
    ninterp_mem_frac: float = 0.5   # CUDA auto-block: fraction of free VRAM after reserving live buffers
    xchunk: int = 0                 # x-loop chunk size for the batched ntheta loops
    xchunk_mb: float = 100.0        # auto-xchunk budget: MB per (chunk, K, K) f64 intermediate
    xchunk_mem_frac: float = 0.10   # CUDA auto-xchunk: fraction of free VRAM budgeted for the (chunk, K, K) chains
    cpu_dec_t: object = 'cpu'       # dec_T placement: False/'gpu' = all GPU, True/'cpu' = all CPU, 'hybrid' = CPU eigendecomposition and GPU sample contractions
    async_cpu_dec_t: bool = True    # overlap CPU dec_T for the next GS iteration with GPU R/Fock/T1 work

# =============================
# THC-sRI-CCSD output dataclass
# =============================

@dataclass
class CCSDOutput:
    # --- ground-state energy ---
    e_scf: float
    t1: torch.Tensor
    T_KL: torch.Tensor
    e_ccsd: float

    # --- perturbative triples ---
    ec_ccsd_t: float = None
    e_ccsd_t: float = None

    # --- singlet excited-state energy ---
    e_exc_s: torch.Tensor = None
    r1_s: torch.Tensor = None
    R_KL_s: torch.Tensor = None
    xo_s: torch.Tensor = None
    yv_s: torch.Tensor = None

    # --- triplet excited-state energy ---
    e_exc_t: torch.Tensor = None
    r1_t: torch.Tensor = None
    R_KL_t: torch.Tensor = None # (root, channel [+,-], K, L).
    xo_t: torch.Tensor = None
    yv_t: torch.Tensor = None

    # --- ground-state lagrangian multiplier ---
    l1: torch.Tensor = None
    L_KL: torch.Tensor = None

    # --- ground-state analytic gradient ---
    gradient: torch.Tensor = None

def print_amplitudes_t1(t1, name = "T", n = 5):
    t1_cpu = t1.cpu().numpy()
    t1_args = np.abs(t1_cpu).ravel().argsort()[::-1][:n]

    print(" largest", name, "1 amplitudes", flush = True)
    for pos in t1_args:
        value = t1_cpu.flat[pos]
        inds = np.unravel_index(pos, t1_cpu.shape)
        print("%4d  %4d            |   %18.12f" %(inds[0], inds[1], value), flush = True)

def diis_cal(state_vectors, error_vectors, max_vec, dtype, device, dtype2, *, fallback_raw = True):

    count = state_vectors.shape[0]
    if count == 0:
        return state_vectors, error_vectors, None
    newest_raw = state_vectors[-1].clone() if fallback_raw else None
    if count < 2:
        return state_vectors, error_vectors, newest_raw

    # drop zero-norm error vectors
    E = error_vectors.to(dtype2)
    norms = torch.sum(E * E, dim = 1)
    eps = torch.finfo(dtype2).eps
    keep = torch.isfinite(norms) & (norms > eps * norms.max())
    if not torch.all(keep).item():
        state_vectors = state_vectors[keep]
        error_vectors = error_vectors[keep]
        count = state_vectors.shape[0]
        if count < 2:
            return state_vectors, error_vectors, newest_raw

    # over capacity: drop the largest-error-norm vector
    if count > max_vec:
        E = error_vectors.to(dtype2)
        drop = int(torch.argmax(torch.sum(E * E, dim = 1)))
        idx = [i for i in range(count) if i != drop]
        state_vectors = state_vectors[idx]
        error_vectors = error_vectors[idx]
        count -= 1

    # prune linear-dependent vectors (eigh on PSD B_ee)
    rcond_lin = 1.0e-8
    while True:
        E = error_vectors.to(dtype2)
        Bee = E @ E.T
        B = torch.empty((count + 1, count + 1), dtype = dtype2, device = device)
        B[:-1, :-1] = Bee
        B[-1, :] = 1.0
        B[:, -1] = 1.0
        B[-1, -1] = 0.0

        if count <= 2:
            break
        Bee = B[:-1, :-1]
        d = torch.diag(Bee)
        if torch.any(d <= 0).item():
            break
        s = d.pow(-0.5)
        Bee_scaled = Bee * s[:, None] * s[None, :]
        evals, evecs = torch.linalg.eigh(Bee_scaled)
        if evals[0] > rcond_lin * evals[-1]:
            break
        drop = int(torch.argmax(torch.abs(evecs[:, 0])))
        idx = [i for i in range(count) if i != drop]
        state_vectors = state_vectors[idx]
        error_vectors = error_vectors[idx]
        count -= 1

    S = torch.diag(B)
    S[:-1] = S[:-1].pow(-0.5)
    S[-1] = 1.0
    B_scaled = B * S[:, None] * S
    resid = torch.zeros(count + 1, dtype = dtype2, device = device)
    resid[-1] = 1.0

    invB = torch.linalg.pinv(B_scaled, rcond = 1.0e-10)
    ci_scaled = invB @ resid

    # sanity checks -> fall back to raw on failure
    solve_resid = torch.linalg.vector_norm(B_scaled @ ci_scaled - resid)
    if not torch.isfinite(solve_resid).item() or solve_resid.item() > 1.0e-6:
        return state_vectors, error_vectors, newest_raw

    ci = ci_scaled * S
    c = ci[:count]
    if not torch.isfinite(c).all().item() or torch.max(torch.abs(c)).item() > 1.0e2:
        return state_vectors, error_vectors, newest_raw

    e_ext = c @ E
    e_ext_norm = torch.linalg.vector_norm(e_ext)
    best_norm = torch.sqrt(torch.min(torch.sum(E * E, dim = 1)))
    if not torch.isfinite(e_ext_norm).item() or e_ext_norm.item() > 1.5 * best_norm.item():
        return state_vectors, error_vectors, newest_raw

    out = torch.zeros(state_vectors.shape[1], dtype = dtype, device = device)
    for k in range(count):
        out += c[k].to(dtype) * state_vectors[k]

    return state_vectors, error_vectors, out

# seed bank
def seed_bank(index):
    seed_1 = [342352351, 324723956, 392374877, 726283351, 234923734, 748573634, 483175321, 171264348, 127925328, 380762749, 513579328, 919272634]
    seed_2 = [765253643, 883754234, 498238439, 698723468, 146125432, 272387235, 263457263, 612515632, 515345416, 112353723, 632845746, 982364522]
    seed_3 = [456123789, 837261549, 291847563, 618392745, 374926158, 529183746, 863749251, 192837465, 748291635, 635428197, 957362814, 284716395]
    return seed_1[index], seed_2[index], seed_3[index]

def use_adaptive_thc_rank(inp, fixed_rank = False):
    return not (fixed_rank or inp.flag_lambda or inp.flag_gradient)

def cp_gram_eigenvectors(flattened_target, column_chunk, device):
    n_targets, n_pairs = flattened_target.shape
    gram = torch.zeros((n_targets, n_targets), dtype = flattened_target.dtype, device = device)
    for start in range(0, n_pairs, column_chunk):
        stop = min(start + column_chunk, n_pairs)
        block = flattened_target[:, start:stop].to(device)
        gram += block @ block.T
        del block
    if not torch.isfinite(gram).all().item():
        raise FloatingPointError("Nonfinite THC initialization Gram matrix")
    _, eigenvectors = torch.linalg.eigh(gram)
    return eigenvectors

def svd_cp_init(L, R, nocc, nvir, naux, dtype2, device, force_gram = False):
    # Tucker-1 + rank-1 slice init for the CP (deterministic, any R)
    n_flat = nocc * nvir
    L_flat = L.reshape(naux, n_flat)
    elem = torch.finfo(dtype2).bits // 8
    if device.type == 'cuda':
        free = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free))
    else:
        budget = 2 << 30
    dense_elements = naux * n_flat
    if device.type == 'cuda':
        # Include the device input, its factorization copy and reduced SVD outputs.
        dense_elements = 2 * dense_elements + min(naux, n_flat) * (naux + n_flat + 1)
    U = S = Vh = None
    full_rank = (nocc * nocc + nvir * nvir) * elem <= budget
    if not force_gram and dense_elements * elem <= budget:
        try:
            L_full = L_flat.to(device)
            U, S, Vh = torch.linalg.svd(L_full, full_matrices = False)
        except RuntimeError as error:
            retryable = isinstance(error, torch.cuda.OutOfMemoryError) or "CUSOLVER_STATUS_INVALID_VALUE" in str(error)
            if device.type != 'cuda' or not retryable:
                raise
            warnings.warn(f"THC target SVD failed on CUDA for shape {(naux, n_flat)}; using the blocked Gram initializer.", RuntimeWarning)
        finally:
            L_full = None
    if U is not None:
        tau = U[:, :R].contiguous()
        P = S[:R, None] * Vh[:R, :]
        del U, S, Vh, L_flat
        xo = torch.empty((R, nocc), dtype = dtype2, device = device)
        yv = torch.empty((R, nvir), dtype = dtype2, device = device)
        for r in range(R):
            u, s, vh = torch.linalg.svd(P[r].reshape(nocc, nvir), full_matrices = full_rank)
            xo[r] = u[:, 0]
            yv[r] = s[0] * vh[0, :]
        del P, u, s, vh
        return xo, yv, tau

    # Reuse each Gram target block across a batch of rank projections.
    col_chunk = max(1, min(n_flat, int(budget / (4 * naux * elem))))
    eigenvectors = cp_gram_eigenvectors(L_flat, col_chunk, device)
    rank = min(R, naux)
    tau = eigenvectors[:, -rank:].flip(1).contiguous()
    del eigenvectors

    xo = torch.empty((R, nocc), dtype = dtype2, device = device)
    yv = torch.empty((R, nvir), dtype = dtype2, device = device)
    rank_batch = max(1, min(rank, 64, budget // (4 * n_flat * elem)))
    for r0 in range(0, rank, rank_batch):
        r1 = min(r0 + rank_batch, rank)
        weights = tau[:, r0:r1].T.contiguous()
        projected = torch.empty((r1 - r0, n_flat), dtype = dtype2, device = device)
        for c0 in range(0, n_flat, col_chunk):
            c1 = min(c0 + col_chunk, n_flat)
            Lc = L_flat[:, c0:c1].to(device)
            projected[:, c0:c1] = weights @ Lc
            del Lc
        for offset in range(r1 - r0):
            u, s, vh = torch.linalg.svd(projected[offset].reshape(nocc, nvir), full_matrices = full_rank)
            xo[r0 + offset] = u[:, 0]
            yv[r0 + offset] = s[0] * vh[0, :]
            del u, s, vh
        del projected, weights
    del L_flat
    return xo, yv, tau

def make_amplitude_cp_initializer(target, device):
    """Cache the Gram initialization for successive ranks of one amplitude target."""
    nocc, nvir, n_targets = target.shape
    n_pairs = nocc * nvir
    flattened_target = target.permute(2, 0, 1).reshape(n_targets, n_pairs)
    itemsize = target.element_size()
    if device.type == 'cuda':
        free_bytes = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free_bytes))
    else:
        budget = 2 << 30
    column_chunk = max(1, min(n_pairs, budget // (4 * n_targets * itemsize)))
    rank_batch = max(1, min(64, budget // (4 * n_pairs * itemsize)))
    full_rank = (nocc * nocc + nvir * nvir) * itemsize <= budget

    # Keep the eigenvectors and initialized components on the host between trials.
    eigenvectors = cp_gram_eigenvectors(flattened_target, column_chunk, device).cpu()
    cached_xo = target.new_empty((0, nocc), device = 'cpu')
    cached_yv = target.new_empty((0, nvir), device = 'cpu')

    def initialize(rank):
        nonlocal cached_xo, cached_yv
        if not 0 < rank <= n_targets:
            raise ValueError("Amplitude CP rank must be within the target dimension")

        tau = eigenvectors[:, -rank:].flip(1).contiguous().to(device)
        cached_rank = cached_xo.shape[0]
        if rank > cached_rank:
            new_xo = target.new_empty((rank - cached_rank, nocc), device = device)
            new_yv = target.new_empty((rank - cached_rank, nvir), device = device)
            for start in range(cached_rank, rank, rank_batch):
                stop = min(start + rank_batch, rank)
                weights = tau[:, start:stop].T.contiguous()
                projected = target.new_empty((stop - start, n_pairs), device = device)
                # Transfer each target block once for the entire batch of components.
                for c0 in range(0, n_pairs, column_chunk):
                    c1 = min(c0 + column_chunk, n_pairs)
                    block = flattened_target[:, c0:c1].to(device)
                    projected[:, c0:c1] = weights @ block
                    del block
                for offset in range(stop - start):
                    matrix = projected[offset].reshape(nocc, nvir)
                    u, s, vh = torch.linalg.svd(matrix, full_matrices = full_rank)
                    component = start - cached_rank + offset
                    new_xo[component] = u[:, 0]
                    new_yv[component] = s[0] * vh[0, :]
                    del matrix, u, s, vh
                del projected, weights
            cached_xo = torch.cat((cached_xo, new_xo.cpu()), dim = 0)
            cached_yv = torch.cat((cached_yv, new_yv.cpu()), dim = 0)

        return cached_xo[:rank].to(device, copy = True), cached_yv[:rank].to(device, copy = True), tau

    return initialize

def als_solve(Gram, rhs, reg, I):
    # Regularized normal-equation solve; a zero ridge keeps the CP fit unbiased.
    if reg > 0.0:
        Gram = Gram + reg * I
    try:
        out = torch.linalg.solve(Gram, rhs)
    except RuntimeError:
        out = torch.linalg.lstsq(Gram, rhs).solution
    if not torch.isfinite(out).all():
        out = torch.linalg.lstsq(Gram, rhs).solution
    return out

def cp_projectors(U_P, n_amp, niter = 500, tol = 1.0e-8, reg = 1.0e-6, device = None,
                  initializer = None):
    # ALS-CP of the normalized common-space targets.
    nocc, nvir, n_rr = U_P.shape
    if device is None:
        device = U_P.device
    dtype2 = U_P.dtype
    offload = U_P.device.type == 'cpu' and device.type != 'cpu'

    if initializer is None:
        xo, yv, tau = svd_cp_init(U_P.permute(2, 0, 1), n_amp, nocc, nvir, n_rr, dtype2, device, force_gram = offload)
    else:
        xo, yv, tau = initializer(n_amp)

    I = torch.eye(n_amp, dtype = dtype2, device = device)
    elem = torch.finfo(dtype2).bits // 8
    if device.type == 'cuda':
        free = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free))
    else:
        budget = 2 << 30
    bW = max(1, min(n_amp, int(budget / (4 * nocc * nvir * elem))))
    bP = max(1, min(n_rr, int(budget / (4 * nocc * max(nvir, n_amp) * elem))))

    host_targets = U_P.permute(2, 0, 1)
    pipeline = None
    if offload and device.type == 'cuda' and bP < n_rr and host_targets.is_pinned() and host_targets.is_contiguous():
        try:
            pipeline = _CPTargetPrefetch(host_targets, bP, device)
        except torch.cuda.OutOfMemoryError:
            warnings.warn("CP prefetch buffers did not fit. Using single-block transfers.", RuntimeWarning)

    def target_blocks():
        if pipeline is not None:
            yield from pipeline
        else:
            for P0 in range(0, n_rr, bP):
                P1 = min(P0 + bP, n_rr)
                yield P0, P1, U_P[:, :, P0:P1].to(device, non_blocking = offload)

    def factor_rhs(tau, factor, contract, n_rows):
        rhs = torch.empty((n_rows, n_amp), dtype = dtype2, device = device)
        if offload and bW < n_amp:
            # Contract each uploaded target block with all rank blocks before releasing it.
            rhs.zero_()
            for P0, P1, Uc in target_blocks():
                for W0 in range(0, n_amp, bW):
                    W1 = min(W0 + bW, n_amp)
                    Ut = torch.einsum('iaP, PW->iaW', Uc, tau[P0:P1, W0:W1])
                    rhs[:, W0:W1].add_(torch.einsum(contract, factor[W0:W1], Ut))
                    del Ut
                del Uc
            return rhs

        for W0 in range(0, n_amp, bW):
            W1 = min(W0 + bW, n_amp)
            if offload:
                Ut = torch.zeros((nocc, nvir, W1 - W0), dtype = dtype2, device = device)
                for P0, P1, Uc in target_blocks():
                    Ut += torch.einsum('iaP, PW->iaW', Uc, tau[P0:P1, W0:W1])
                    del Uc
            else:
                Ut = torch.einsum('iaP, PW->iaW', U_P, tau[:, W0:W1])
            rhs[:, W0:W1] = torch.einsum(contract, factor[W0:W1], Ut)
            del Ut
        return rhs

    for _ in range(niter):
        xo_old, yv_old, tau_old = xo, yv, tau
        # xo and yv use the same tau, and yv and tau use the same updated xo.
        tau_gram = tau.T @ tau
        rhs = factor_rhs(tau, yv, 'Wa, iaW->iW', nocc)
        Gram = (yv @ yv.T).mul_(tau_gram)
        xo = als_solve(Gram, rhs.T, reg, I)
        del Gram, rhs

        xo_gram = xo @ xo.T
        rhs = factor_rhs(tau, xo, 'Wi, iaW->aW', nvir)
        Gram = xo_gram * tau_gram
        del tau_gram
        yv = als_solve(Gram, rhs.T, reg, I)
        del Gram, rhs

        # tau update
        rhs = torch.empty((n_rr, n_amp), dtype = dtype2, device = device)
        for P0, P1, Uc in target_blocks():
            Uy = torch.einsum('iaP, Wa->iPW', Uc, yv)
            rhs[P0:P1] = torch.einsum('Wi, iPW->PW', xo, Uy)
            del Uc, Uy
        Gram = (yv @ yv.T).mul_(xo_gram)
        del xo_gram
        tau = als_solve(Gram, rhs.T, reg, I).T
        del Gram, rhs
        dx = (xo - xo_old).abs().max() / xo.abs().max()
        dy = (yv - yv_old).abs().max() / yv.abs().max()
        dt = (tau - tau_old).abs().max() / tau.abs().max()
        if max(dx, dy, dt) <= tol:
            break

    return xo, yv

def normalize_amplitude_factors(xo, yv, n_amp):
    x_norm = torch.linalg.vector_norm(xo, dim = 1)
    y_norm = torch.linalg.vector_norm(yv, dim = 1)
    if ((x_norm > 0) & (y_norm > 0) & torch.isfinite(x_norm) & torch.isfinite(y_norm)).all():
        xo /= x_norm[:, None]
        yv /= y_norm[:, None]
        return xo, yv, n_amp
    del x_norm, y_norm

    if not (torch.isfinite(xo).all() & torch.isfinite(yv).all()):
        raise FloatingPointError("Nonfinite amplitude CP factors before normalization")

    # Test for exact zeros and scale first to avoid norm underflow or overflow.
    x_scale = xo.abs().amax(dim = 1)
    y_scale = yv.abs().amax(dim = 1)
    keep = (x_scale > 0) & (y_scale > 0)
    active_rank = int(keep.sum())
    if active_rank == 0:
        raise RuntimeError("Amplitude CP fit returned no nonzero product factors")
    if active_rank < n_amp:
        print(" dropped %d zero amplitude CP factors" % (n_amp - active_rank), flush = True)
    x = xo[keep].double() / x_scale[keep, None]
    y = yv[keep].double() / y_scale[keep, None]
    del x_scale, y_scale, keep
    x /= torch.linalg.vector_norm(x, dim = 1)[:, None]
    y /= torch.linalg.vector_norm(y, dim = 1)[:, None]
    return x.to(xo.dtype), y.to(yv.dtype), active_rank

def ls_thc_eri(L_ia, n_thc, rcond_g, niter = 500, tol = 1.0e-8, reg = 1.0e-6, chunk = 0, diag = 0, line_search = 1):
    # Unweighted ALS LS-THC of the (ia|Q) vectors (Eq.20), Q-chunked
    offload = not isinstance(L_ia, torch.Tensor)
    if offload:
        L_cpu = L_ia.data
        device = L_ia.device
    else:
        L_cpu = L_ia
        device = L_cpu.device
    naux, nocc, nvir = L_cpu.shape
    dtype2 = L_cpu.dtype

    xo, yv, tau = svd_cp_init(L_cpu, n_thc, nocc, nvir, naux, dtype2, device)
    I = torch.eye(n_thc, dtype = dtype2, device = device)

    elem = torch.finfo(dtype2).bits // 8
    if device.type == 'cuda':
        free = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free))
    else:
        budget = 2 << 30
    if chunk <= 0:
        chunk = budget // (4 * nocc * max(nvir, n_thc) * elem)
    chunk = max(1, min(chunk, naux))
    bW = max(1, min(n_thc, budget // (4 * nocc * nvir * elem)))
    reuse_ut = bW == n_thc
    normB2 = (torch.linalg.vector_norm(L_cpu) ** 2).to(device)
    for _it in range(niter):
        xo_old, yv_old, tau_old = xo, yv, tau
        # xo update, W-chunked to avoid a full (nocc, nvir, n_thc) temporary
        rhs = torch.empty((n_thc, nocc), dtype = dtype2, device = device)
        for W0 in range(0, n_thc, bW):
            W1 = min(W0 + bW, n_thc)
            Ut = torch.zeros(nocc, nvir, W1 - W0, dtype = dtype2, device = device)
            for Q0 in range(0, naux, chunk):
                Q1 = min(Q0 + chunk, naux)
                Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
                Ut += torch.einsum('iaQ, QW->iaW', Uc, tau[Q0:Q1, W0:W1])
                del Uc
            rhs[W0:W1] = torch.einsum('Wa, iaW->Wi', yv[W0:W1], Ut)
            if not reuse_ut:
                del Ut
        tau_gram = tau.T @ tau
        Gram = (yv @ yv.T) * tau_gram
        xo = als_solve(Gram, rhs, reg, I)
        del rhs
        rhs = torch.empty((n_thc, nvir), dtype = dtype2, device = device)
        if reuse_ut:
            # tau has not changed; keep the single rank block through the xo solve.
            rhs[:] = torch.einsum('Wi, iaW->Wa', xo, Ut)
            del Ut
        else:
            for W0 in range(0, n_thc, bW):
                W1 = min(W0 + bW, n_thc)
                Ut = torch.zeros(nocc, nvir, W1 - W0, dtype = dtype2, device = device)
                for Q0 in range(0, naux, chunk):
                    Q1 = min(Q0 + chunk, naux)
                    Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
                    Ut += torch.einsum('iaQ, QW->iaW', Uc, tau[Q0:Q1, W0:W1])
                    del Uc
                rhs[W0:W1] = torch.einsum('Wi, iaW->Wa', xo[W0:W1], Ut)
                del Ut
        Gram = (xo @ xo.T) * tau_gram
        del tau_gram
        yv = als_solve(Gram, rhs, reg, I)
        del rhs
        rhs = torch.empty(naux, n_thc, dtype = dtype2, device = device)
        for Q0 in range(0, naux, chunk):
            Q1 = min(Q0 + chunk, naux)
            Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
            Uy = torch.einsum('iaQ, Wa->iQW', Uc, yv)
            rhs[Q0:Q1] = torch.einsum('Wi, iQW->QW', xo, Uy)
            del Uc, Uy
        Gram = (xo @ xo.T) * (yv @ yv.T)
        tau = als_solve(Gram, rhs.T, reg, I).T
        if line_search:
            rho = min((_it + 1.0) ** (1.0 / 3.0), 5.0)
            xo_ext = xo_old + rho * (xo - xo_old)
            yv_ext = yv_old + rho * (yv - yv_old)
            tau_ext = tau_old + rho * (tau - tau_old)
            sse = torch.zeros((), dtype = dtype2, device = device)
            sse_ext = torch.zeros((), dtype = dtype2, device = device)
            for Q0 in range(0, naux, chunk):
                Q1 = min(Q0 + chunk, naux)
                Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
                fit = torch.einsum('Wi, Wa, QW->iaQ', xo, yv, tau[Q0:Q1])
                fit_ext = torch.einsum('Wi, Wa, QW->iaQ', xo_ext, yv_ext, tau_ext[Q0:Q1])
                diff = Uc - fit
                diff_ext = Uc - fit_ext
                sse += torch.sum(diff * diff)
                sse_ext += torch.sum(diff_ext * diff_ext)
                del Uc, fit, fit_ext, diff, diff_ext
            if sse_ext < sse:
                xo, yv, tau = xo_ext, yv_ext, tau_ext
            del xo_ext, yv_ext, tau_ext, sse, sse_ext
        dx = (xo - xo_old).abs().max() / xo.abs().max()
        dy = (yv - yv_old).abs().max() / yv.abs().max()
        dt = (tau - tau_old).abs().max() / tau.abs().max()
        if diag and (_it % 100 == 0 or _it == niter - 1):
            G_amp = (xo @ xo.T) * (yv @ yv.T)
            z_tmp = tau.T @ tau
            ip = torch.sum(rhs * tau)
            fit2 = torch.sum(G_amp * z_tmp)
            rel = torch.sqrt(torch.clamp(normB2 - 2.0 * ip + fit2, min = 0.0) / normB2)
            print(" THC-ALS %4d  rel = %.3e  d(x,y,t) = %.2e %.2e %.2e" %
                  (_it, rel.item(), dx.item(), dy.item(), dt.item()), flush = True)
            del G_amp, z_tmp, ip, fit2, rel
        if max(dx, dy, dt) <= tol:
            break

    if diag:
        S = (xo @ xo.T) * (yv @ yv.T)
        ev_S = torch.linalg.eigvalsh(0.5 * (S + S.T))
        keep_S = (ev_S >= rcond_g).sum().item()
        print(" S_KL eig min/max = %.3e %.3e  kept = %d/%d" % (ev_S[0].item(), ev_S[-1].item(), keep_S, n_thc), flush = True)
        del S, ev_S

    # Use the fitted ALS coefficients directly; avoids S^-1 amplification
    z = tau.T @ tau
    z = 0.5 * (z + z.T)
    return xo, yv, z

def mp2_pair_spectrum(po, hv, metric, eo, ev, rank_limit, dtype):
    # The MP2 reference uses the original ovov THC factors and exact gaps.
    ninterp, nocc = po.shape
    nvir = hv.shape[1]
    nov = nocc * nvir
    column_on_gpu = nov > 512 and po.is_cuda
    spectrum_device = po.device if column_on_gpu else torch.device('cpu')
    if column_on_gpu:
        po_gpu, hv_gpu, metric_gpu = po, hv, metric
    po, hv, metric = po.cpu(), hv.cpu(), metric.cpu()
    gaps = (ev.cpu().double()[None, :] - eo.cpu().double()[:, None]).flatten()
    if not torch.all(gaps > 0):
        raise RuntimeError("MP2 initialization requires positive orbital-energy gaps")
    if not column_on_gpu:
        pairs = (po.T[:, None, :] * hv.T[None, :, :]).reshape(nov, ninterp)
        del po, hv
    tile_size = max(1, min(nov, (128 << 20) // (16 * max(ninterp, nov if nov <= 512 else rank_limit))))

    if nov <= 512:
        core = torch.empty((nov, nov), dtype = torch.float64)
        for p0 in range(0, nov, tile_size):
            p1 = min(p0 + tile_size, nov)
            block = (pairs[p0:p1] @ metric) @ pairs.T
            core[p0:p1] = -block.double() / (gaps[p0:p1, None] + gaps[None, :])
            del block
        values, vectors = torch.linalg.eigh(0.5 * (core + core.T))
        return values.to(dtype), vectors.to(dtype), 0.0

    metric64 = metric.double()
    diag = torch.empty(nov, dtype = torch.float64)
    for p0 in range(0, nov, tile_size):
        p1 = min(p0 + tile_size, nov)
        if column_on_gpu:
            rows = torch.arange(p0, p1, device = 'cpu')
            tile = (po.T[rows // nvir] * hv.T[rows % nvir]).double()
        else:
            tile = pairs[p0:p1].double()
        diag[p0:p1] = ((tile @ metric64) * tile).sum(1) / (2.0 * gaps[p0:p1])
        del tile
    diag.clamp_min_(0.0)
    pivot_tol = 1.0e-4 * diag.max().item()
    limit = min(nov, ninterp + rank_limit)
    capacity = min(64, limit)
    factors = torch.empty((capacity, nov), dtype = dtype)
    rank = 0
    while rank < limit:
        pivot = diag.argmax().item()
        pivot_diag = diag[pivot].item()
        if pivot_diag <= pivot_tol:
            break
        if rank == capacity:
            capacity = min(limit, 2 * capacity)
            larger = torch.empty((capacity, nov), dtype = dtype)
            larger[:rank] = factors
            factors = larger
            del larger
        if column_on_gpu:
            i, a = divmod(pivot, nvir)
            weights = metric_gpu @ (po_gpu[:, i] * hv_gpu[:, a])
            numerator = ((po_gpu.T * weights[None, :]) @ hv_gpu).reshape(-1).cpu()
            del weights
        else:
            numerator = pairs @ (metric @ pairs[pivot])
        column = numerator.double() / (gaps + gaps[pivot])
        del numerator
        if rank:
            column -= (factors[:rank].T @ factors[:rank, pivot].contiguous()).double()
        root = np.sqrt(pivot_diag)
        column /= root
        column[pivot] = root
        factors[rank] = column
        diag.sub_(column.square()).clamp_min_(0.0)
        diag[pivot] = 0.0
        rank += 1
        del column

    remainder_trace = diag.sum().item()
    if column_on_gpu:
        del po_gpu, hv_gpu, metric_gpu, po, hv
    else:
        del pairs
    del metric64, diag, gaps
    if not rank:
        return torch.zeros(1, dtype = dtype), torch.zeros((nov, 1), dtype = dtype), 0.0

    factors = factors[:rank]
    tile_size = max(1, min(nov, (128 << 20) // (16 * rank)))

    def factor_spectrum(work_device):
        gpu = work_device.type == 'cuda'
        gram = torch.zeros((rank, rank), dtype = torch.float64, device = work_device)
        for p0 in range(0, nov, tile_size):
            block = factors[:, p0:p0 + tile_size]
            if gpu:
                tile = block.contiguous().to(work_device, dtype = torch.float64)
                gram.addmm_(tile, tile.T)
            else:
                tile = block.double().contiguous()
                gram += tile @ tile.T
            del block, tile
        gram = gram.cpu()
        values, directions = torch.linalg.eigh(gram)
        del gram
        keep = values > torch.finfo(torch.float64).eps * rank * values[-1]
        values, directions = values[keep], directions[:, keep] * values[keep].rsqrt()
        del keep
        directions = directions.to(work_device)
        vectors = torch.empty((nov, values.numel()), dtype = dtype)
        for p0 in range(0, nov, tile_size):
            p1 = min(p0 + tile_size, nov)
            block = factors[:, p0:p1]
            if gpu:
                tile = block.contiguous().to(work_device, dtype = torch.float64)
                vectors[p0:p1] = (tile.T @ directions).to(dtype).cpu()
                del tile
            else:
                vectors[p0:p1] = block.T.double() @ directions
            del block
        return values, vectors

    spectrum = None
    try:
        spectrum = factor_spectrum(spectrum_device)
    except torch.cuda.OutOfMemoryError:
        if not column_on_gpu:
            raise
        warnings.warn("MP2 spectrum buffers did not fit. Computing the Gram matrix and back-projection on CPU.", RuntimeWarning)
    if spectrum is None:
        spectrum = factor_spectrum(torch.device('cpu'))
    values, vectors = spectrum
    del spectrum
    ref_bound = remainder_trace / values.norm().item()
    print(" MP2 Cholesky rank = %d  relative trace bound = %.3e" % (rank, ref_bound), flush = True)
    return (-values).to(dtype), vectors, ref_bound

def sylvester_spectrum(xo, yv, eo, ev, transform):
    xo64, yv64 = xo.double(), yv.double()
    H = (xo64 @ xo64.T) * ((yv64 * ev.double()[None, :]) @ yv64.T)
    H -= (yv64 @ yv64.T) * ((xo64 * eo.double()[None, :]) @ xo64.T)
    transform = transform.double()
    H = transform.T @ H @ transform
    gaps, rotation = torch.linalg.eigh(0.5 * (H + H.T))
    if not torch.all(gaps > 0):
        raise RuntimeError("The retained THC orbital-gap spectrum must be positive")
    return gaps, rotation

def solve_sylvester(rhs, gaps, omega = None, rotation = None):
    # In the orthonormal orbital-gap eigenbasis both Sylvester legs are diagonal.
    denominator = -(gaps[:, None] + gaps[None, :])
    if omega is not None:
        denominator += omega
        floor = torch.finfo(rhs.dtype).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
    if rotation is None:
        return rhs / denominator
    solution = (rotation.T @ rhs @ rotation) / denominator
    return rotation @ solution @ rotation.T

# =====================================================================
# CPU offload for the large (ntheta, ...) tensors
# with cpu_offload the ntheta-indexed tensors live in pinned CPU memory
# and each [s:e] chunk is streamed to the GPU just before use, so the GPU
# only ever holds one xchunk slice (device peak no longer grows with ntheta)
# =====================================================================

class NthetaBuffer:
    __slots__ = ('data', 'device', 'pinned')

    def __init__(self, shape, dtype, device, pin = True):
        try:
            self.data = torch.empty(shape, dtype = dtype, pin_memory = pin)
            self.pinned = pin
        except Exception:
            self.data = torch.empty(shape, dtype = dtype)
            self.pinned = False
        self.device = device

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    def permute(self, *dims):
        out = NthetaBuffer.__new__(NthetaBuffer)
        out.data = self.data.permute(*dims)
        out.device = self.device
        out.pinned = self.pinned
        return out

    def to(self, dtype = None):
        if dtype is None or dtype == self.data.dtype:
            return self
        out = NthetaBuffer.__new__(NthetaBuffer)
        out.data = self.data.to(dtype) # full conversion happens on CPU
        out.device = self.device
        out.pinned = False
        return out

    def __getitem__(self, key):
        x = self.data[key]
        if isinstance(x, torch.Tensor) and not x.is_cuda:
            x = x.to(self.device, non_blocking = self.pinned)
        return x

    def __setitem__(self, key, value):
        if value.is_cuda:
            self.data[key].copy_(value.detach(), non_blocking = False)
        else:
            self.data[key].copy_(value)

def ntheta_zeros(shape, dtype, device, offload):
    if offload:
        b = NthetaBuffer(shape, dtype, device, pin = True)
        b.data.zero_()
        return b
    return torch.zeros(shape, dtype = dtype, device = device)

def ntheta_empty(shape, dtype, device, offload):
    if offload:
        return NthetaBuffer(shape, dtype, device, pin = True)
    return torch.empty(shape, dtype = dtype, device = device)

# prefetch the next chunk on a separate CUDA stream; reuse per-device streams and events
_PREFETCH_POOLS = {}

class _PrefetchPool:
    __slots__ = ('stream', 'events')

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device = device)
        self.events = [torch.cuda.Event() for _ in range(2)]

def _prefetch_pool(device):
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    pool = _PREFETCH_POOLS.get(index)
    if pool is None:
        pool = _PrefetchPool(index)
        _PREFETCH_POOLS[index] = pool
    return pool

class Prefetch:
    __slots__ = ('bufs', 'ntheta', 'xchunk', 'cs', 'evs', 'offload')

    def __init__(self, bufs, ntheta, xchunk):
        self.bufs = bufs
        self.ntheta = ntheta
        self.xchunk = max(1, xchunk)
        self.offload = (torch.cuda.is_available()
                        and any(isinstance(b, NthetaBuffer) and b.pinned for b in bufs))
        if self.offload:
            pool = _prefetch_pool(torch.cuda.current_device())
            self.cs = pool.stream
            self.evs = pool.events
        else:
            self.cs = None
            self.evs = None

    def _fetch(self, s, e, i):
        if self.offload:
            with torch.cuda.stream(self.cs):
                chunk = tuple(b[s:e] for b in self.bufs)
            self.evs[i].record(self.cs)
            return chunk
        return tuple(b[s:e] for b in self.bufs)

    def __iter__(self):
        n = self.ntheta
        x = self.xchunk
        s, e = 0, min(x, n)
        cur = self._fetch(s, e, 0)
        while s < n:
            s2, e2 = e, min(e + x, n)
            nxt = self._fetch(s2, e2, 1) if s2 < n else None
            if self.offload:
                torch.cuda.current_stream().wait_event(self.evs[0])
            yield s, e, *cur
            if self.offload:
                # prevent buffer reuse while the main stream still reads cur
                main = torch.cuda.current_stream()
                for t in cur:
                    t.record_stream(main)
            s, e, cur = s2, e2, nxt
            if s >= n:
                break
            if self.offload:
                self.evs[0], self.evs[1] = self.evs[1], self.evs[0]

class _CPTargetPrefetch:
    # Keep two target tiles in VRAM and reuse a slot only after its contractions finish.
    def __init__(self, host, block, device):
        self.host = host
        self.total, nocc, nvir = host.shape
        self.block = block
        self.compute = torch.cuda.current_stream(device)
        self.copy = torch.cuda.Stream(device = device)
        self.buffers = [torch.empty((block, nocc, nvir), dtype = host.dtype, device = device) for _ in range(2)]
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.consumed = [torch.cuda.Event() for _ in range(2)]
        self.used = [False, False]
        for buffer in self.buffers:
            buffer.record_stream(self.copy)

    def _schedule(self, start, index):
        end = min(start + self.block, self.total)
        with torch.cuda.stream(self.copy):
            if self.used[index]:
                self.copy.wait_event(self.consumed[index])
            self.buffers[index][:end - start].copy_(self.host[start:end], non_blocking = True)
            self.ready[index].record(self.copy)

    def __iter__(self):
        self._schedule(0, 0)
        for step, start in enumerate(range(0, self.total, self.block)):
            index = step % 2
            end = min(start + self.block, self.total)
            self.compute.wait_event(self.ready[index])
            if end < self.total:
                self._schedule(end, 1 - index)
            yield start, end, self.buffers[index][:end - start].permute(1, 2, 0)
            self.consumed[index].record(self.compute)
            self.used[index] = True

# once-per-solve spectrum / truncation summary from the first dec_T call
dec_T_diag_done = False
dec_T_check_done = False

# decompose T_KL
def dec_t_mode(value):
    if isinstance(value, str):
        value = value.lower()
        if value in ('hybrid', 'mixed'):
            return 'hybrid'
        if value in ('cpu', 'true', '1'):
            return 'cpu'
        return 'gpu'
    return 'cpu' if bool(value) else 'gpu'

def dec_T(T, xo, yv, seed, out = None, truncate = True):
    n_amp = T.shape[0]
    ntheta = inp.ntheta
    dtype = inp.dtype
    device = inp.device
    dtype2 = inp.dtype2
    xchunk = inp.xchunk

    mode = dec_t_mode(inp.cpu_dec_t)
    offload = inp.cpu_offload
    tau_dec = inp.tau_dec if truncate else 0.0

    cpu_spectral = mode in ('cpu', 'hybrid')
    work_device = torch.device('cpu') if cpu_spectral else device
    sample_device = torch.device('cpu') if mode == 'cpu' else device
    if cpu_spectral:
        T = T.detach().to(work_device)
    if mode == 'cpu':
        xo = xo.detach().to(work_device)
        yv = yv.detach().to(work_device)

    T = 0.5 * (T + T.T)
    eval, evec = torch.linalg.eigh(T)

    # truncate eigenvalues below tau_dec * max|lambda| to suppress sampling noise
    if tau_dec > 0.0:
        tau = tau_dec * torch.max(torch.abs(eval))
        keep = torch.abs(eval) >= tau
        if not keep.any():
            keep[torch.argmax(torch.abs(eval))] = True
        eval_k = torch.where(keep, eval, torch.zeros_like(eval))
    else:
        tau = 0.0
        eval_k = eval

    global dec_T_check_done
    if not dec_T_check_done:
        dec_T_check_done = True
        eig_residual = T @ evec
        eig_residual -= evec * eval
        max_error = torch.max(torch.abs(eig_residual))
        if max_error > torch.max(torch.abs(T)) / 10000:
            print(f"\n max_error: {max_error.item()}")
            print(f" max_TKL:    {torch.max(torch.abs(T)).item()}")
            raise RuntimeError("dec_T: eigendecomposition of T large error!")
        del eig_residual, max_error

    global dec_T_diag_done
    if tau_dec > 0.0 and not dec_T_diag_done:
        dec_T_diag_done = True
        lam_max = torch.max(torch.abs(eval)).item()
        if lam_max > 0.0:
            tail = (torch.abs(eval) < 1.0e-6 * lam_max).float().mean().item()
            print(" dec_T spectrum: max|lambda| = %.3e  min|lambda| = %.3e  n_minus = %d  tail(|lambda| < 1e-6*max) = %.1f%%" %(
                lam_max, torch.min(torch.abs(eval)).item(), int(torch.sum(eval < 0).item()), 100.0 * tail), flush = True)
            print(" dec_T truncation: tau = %.1e (rel) -> kept %d / %d" %(
                tau, int(keep.sum().item()), n_amp), flush = True)

    minus = eval_k < 0
    plus = eval_k > 0
    evec_minus = evec[:, minus].to(device = sample_device, dtype = dtype2)
    evec_plus = evec[:, plus].to(device = sample_device, dtype = dtype2)
    eval_minus = torch.sqrt(- eval_k[minus]).to(device = sample_device, dtype = dtype2)
    eval_plus = torch.sqrt(eval_k[plus]).to(device = sample_device, dtype = dtype2)
    del eval, evec, eval_k, minus, plus

    if mode == 'hybrid':
        xo = xo.to(device)
        yv = yv.to(device)
    rng = torch.Generator(device = sample_device)
    rng.manual_seed(seed)

    # build the (ntheta, nvir, nocc) outputs in x-chunks
    nocc_d = xo.shape[1]
    nvir_d = yv.shape[1]
    if xchunk <= 0:
        xchunk = max(1, min(1024, int(2.0e8 / (n_amp * n_amp * 8))))
    # out = pre-allocated (GPU-resident) output pair: write the chunks in place
    if out is not None:
        Rvo_TKL_minus_a, Rvo_TKL_plus_a = out
    else:
        # honor sample offload independently of the decomposition device
        result_offload = bool(offload)
        Rvo_TKL_minus_a = ntheta_empty((ntheta, nvir_d, nocc_d), dtype, device, result_offload)
        Rvo_TKL_plus_a = ntheta_empty((ntheta, nvir_d, nocc_d), dtype, device, result_offload)
    for s in range(0, ntheta, xchunk):
        e = min(s + xchunk, ntheta)
        theta_P_p = torch.randint(0, 2, (e - s, n_amp), dtype = dtype2, device = sample_device, generator = rng)
        theta_P_p = 2.0 * theta_P_p - 1.0
        L = ((theta_P_p @ evec_minus) * eval_minus) @ evec_minus.T
        Rvo_TKL_minus_a[s:e] = torch.einsum('xW, Wi, Wa->xai', L, xo, yv).to(dtype)
        del L
        L = ((theta_P_p @ evec_plus) * eval_plus) @ evec_plus.T
        Rvo_TKL_plus_a[s:e] = torch.einsum('xW, Wi, Wa->xai', L, xo, yv).to(dtype)
        del theta_P_p, L

    del evec_minus, evec_plus, eval_minus, eval_plus

    return Rvo_TKL_minus_a, Rvo_TKL_plus_a

# =====================================================================
# frozen-core helpers: number of core electrons per element (by period),
# used to derive the frozen core orbitals automatically for molecules
# containing atoms from different periods
# =====================================================================

_CORE_ELECTRONS_BY_Z = {}
for _z in range(1, 119):
    if _z <= 2:
        _n = 0
    elif _z <= 10:
        _n = 2
    elif _z <= 18:
        _n = 10
    elif _z <= 36:
        _n = 18
    elif _z <= 54:
        _n = 36
    elif _z <= 86:
        _n = 54
    else:
        _n = 86
    _CORE_ELECTRONS_BY_Z[_z] = _n

def configure_blocks(inp, norb, naux, nocc, nvir):
    given = (inp.vir_block, inp.occ_block, inp.aux_block)
    vals = [v if v is not None and v > 0 else 16 for v in given]
    vals[0] = min(nvir, vals[0])
    if inp.device.type != "cuda":
        inp.vir_block, inp.occ_block, inp.aux_block = vals
        return

    # Limit auxiliary blocks using the RI transform's temporary storage.
    elem = torch.empty((), dtype = inp.dtype).element_size()
    b = torch.empty((), dtype = inp.dtype2).element_size()
    ao_bytes = elem + (b if inp.dtype != inp.dtype2 else 0)
    bytes_per_aux = norb * norb * ao_bytes + nocc * (norb + nvir) * b
    aux_limit = max(1, min(naux, (4 << 30) // bytes_per_aux))
    vals[2] = min(vals[2], aux_limit)
    if all(v is not None and v > 0 for v in given):
        inp.vir_block, inp.occ_block, inp.aux_block = vals
        return

    free, _ = torch.cuda.mem_get_info(inp.device)
    budget = max(16.0e6, 0.10 * free)

    def choose(dim, row, square = 0):
        block = 1
        while block * 2 <= dim:
            trial = block * 2
            need = (2.0 * trial * row + trial * trial * square) * b
            if need > budget:
                break
            block = trial
        return block

    if inp.vir_block is None or inp.vir_block <= 0:
        vals[0] = choose(nvir, nocc * norb, nocc)
    if inp.occ_block is None or inp.occ_block <= 0:
        vals[1] = choose(nocc, naux * nvir, nvir * nvir)
    if inp.aux_block is None or inp.aux_block <= 0:
        vals[2] = min(choose(naux, max(norb * nocc, nocc * nvir)), aux_limit)
    inp.vir_block, inp.occ_block, inp.aux_block = vals
    print(" auto blocks: vir = %d occ = %d aux = %d (free GPU memory %.2f GB)" % (*vals, free / 1e9), flush = True)

    inp.vir_block = max(1, min(nvir, inp.vir_block))
    inp.occ_block = max(1, min(nocc, inp.occ_block))
    inp.aux_block = max(1, min(naux, inp.aux_block))

def auto_xchunk(inp, ninterp):
    if inp.xchunk > 0:
        return inp.xchunk
    elem = float(torch.empty(0, dtype = inp.dtype2).element_size())
    if inp.device.type == 'cuda':
        try:
            free, _ = torch.cuda.mem_get_info(inp.device)
            budget = max(16.0e6, inp.xchunk_mem_frac * free)
            n_conc = 8.0 # concurrent chains + staging
            xc = int(budget / (ninterp * ninterp * elem * n_conc))
            return max(1, min(1024, xc))
        except Exception:
            pass
    budget = max(8.0, inp.xchunk_mb) * 1.0e6
    return max(1, min(1024, int(budget / (ninterp * ninterp * elem))))


# =====================================================================
# ground-state solver: CCSDInput -> (partial CCSDOutput, internal state)
# =====================================================================

def half_transform_ao_ri(ao_integrals, weights, Cocc, Cvir, occupied, virtual, ao_block):
    """Contract CPU AO integrals into occupied and virtual half-transforms."""
    norb, _, naux = ao_integrals.shape
    nrows = weights.shape[0]
    tile_width = ao_block * norb
    elem, elem2 = weights.element_size(), Cocc.element_size()
    aux_block = max(1, min(naux, (128 << 20) // (tile_width * elem)))
    row_block = max(1, min(nrows, (512 << 20) // (tile_width * (elem + 3 * elem2))))
    ao_dtype = np.float32 if weights.dtype == torch.float32 else np.float64
    for a0 in range(0, norb, ao_block):
        a1 = min(a0 + ao_block, norb)
        for r0 in range(0, nrows, row_block):
            r1 = min(r0 + row_block, nrows)
            result = weights.new_zeros((r1 - r0, (a1 - a0) * norb))
            for p0 in range(0, naux, aux_block):
                p1 = min(p0 + aux_block, naux)
                tile = np.ascontiguousarray(
                    ao_integrals[a0:a1, :, p0:p1].transpose(2, 0, 1), dtype = ao_dtype)
                tile_device = torch.from_numpy(tile.reshape(p1 - p0, -1)).to(weights.device)
                result += weights[r0:r1, p0:p1] @ tile_device
                del tile, tile_device
            block = result.reshape(r1 - r0, a1 - a0, norb).to(Cocc.dtype)
            # AO integrals are symmetric in the two AO indices, so the same
            # row tile supplies the occupied half-transform's column tile.
            occupied[r0:r1, :, a0:a1] = Cocc.T @ block.transpose(1, 2).contiguous()
            if virtual is not None:
                virtual[r0:r1, a0:a1, :] = block @ Cvir
            del block, result


def solve_ground_state(inp):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
    m_print = inp.m_print
    m_debug = inp.m_debug

    # random seeds
    seed_index = inp.seed_index
    seed_1, seed_2, seed_3 = seed_bank(seed_index)

    # RHF calculation with density fitting
    t_ = time.time()
    mol = gto.M(
        atom = inp.atom,
        basis = inp.basis,
        symmetry = inp.symmetry,
        unit = inp.unit,
        verbose = inp.verbose,
    )
    mf = scf.RHF(mol)
    mf = df.density_fit(mf, auxbasis = inp.aux_basis)
    mf.conv_tol = inp.scf_conv_tol
    if inp.hf_threads is None:
        e_scf = mf.kernel()
    else:
        print("", flush = True)
        if isinstance(inp.hf_threads, bool) or not isinstance(inp.hf_threads, (int, np.integer)) or inp.hf_threads <= 0:
            raise ValueError("hf_threads must be a positive integer or None")
        with lib.with_omp_threads(int(inp.hf_threads)):
            print(" HF OpenMP threads:", lib.num_threads(), flush = True)
            e_scf = mf.kernel()
    print(" HF energy: %.6f a.u." % e_scf, flush = True)
    print(" HF time:   %.6f s" % (time.time() - t_), flush = True)

    # coefficient and orbital energy
    C = torch.tensor(mf.mo_coeff, dtype = dtype, device = device)
    epsilon = torch.tensor(mf.mo_energy, dtype = dtype2, device = device)
    # preserve the original MO coefficient precision for the THC fit
    C_sel = torch.tensor(mf.mo_coeff, dtype = dtype2, device = device)

    nmo = C.shape[1]
    nocc = mol.nelectron // 2
    nvir = nmo - nocc
    norb = C.shape[0]
    print("\n nmo =", nmo, "nvir =", nvir, "nocc =", nocc, flush = True)

    ncore = sum(_CORE_ELECTRONS_BY_Z[z] for z in mol.atom_charges()) // 2 if inp.auto_frozen_core else 0
    nocc_act = nocc - ncore
    if ncore:
        print(" frozen core: ncore =", ncore, " active occupied =", nocc_act, flush = True)
        if ncore > nocc:
            raise ValueError("frozen core ncore = %d exceeds occupied orbitals %d; check basis / ECP" % (ncore, nocc))

    # canonicalize MO ordering by energy
    idx = torch.cat([torch.argsort(epsilon[:nocc]), nocc + torch.argsort(epsilon[nocc:])])
    C = C[:, idx]
    epsilon = epsilon[idx]

    idx_sel = idx
    C_sel = C_sel[:, idx_sel]
    idx_np = idx.cpu().numpy()
    mf.mo_coeff = mf.mo_coeff[:, idx_np]
    mf.mo_energy = mf.mo_energy[idx_np]
    del idx, idx_np

    # slices for active occupied and virtual orbitals (frozen core excluded)
    o = slice(ncore, nocc)
    v = slice(nocc, nmo)

    Cvir = C[:, v]
    Cocc = C[:, o]
    Cvir_sel = C_sel[:, v]
    Cocc_sel = C_sel[:, o]
    del C_sel

    # orbital energy
    eo = epsilon[ncore:nocc]
    ev = epsilon[nocc:]
    del idx_sel
    #print("\n eo:\n", eo.cpu().numpy(), flush = True)
    #print("\n ev:\n", ev.cpu().numpy(), flush = True)

    # nocc denotes the number of ACTIVE occupied orbitals (frozen-core orbitals excluded)
    nocc = nocc_act

    # orbital energy difference
    Dai = eo[None, :] - ev[:, None] # (a, i), e[i] - e[a]

    # ---- RI ----
    t_ = time.time()

    # auxiliary basis
    aux_basis = inp.aux_basis
    auxmol = df.addons.make_auxmol(mol, auxbasis = aux_basis)
    naux = auxmol.nao_nr()
    configure_blocks(inp, norb, naux, nocc, nvir)
    aux_block = inp.aux_block
    #vir_block = inp.vir_block
    #occ_block = inp.occ_block
    print(" blocks: vir = %d occ = %d aux = %d" % (inp.vir_block, inp.occ_block, inp.aux_block), flush = True)

    # (alpha, beta | A)
    A_ab_np = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e')
    # Keep FP64 integrals on the host and bound the AO tile sent to the GPU.
    rank_ao_block = max(1, min(norb, (512 << 20) // (8 * naux * norb)))

    # (Q|R)
    V_np = auxmol.intor('int2c2e')
    V = torch.tensor(V_np, dtype = torch.float64, device = device)
    del V_np, auxmol
    # diagonalize
    Ve, Vu = torch.linalg.eigh(V)

    # V^-1/2
    V_inv_half = (Vu * (Ve ** -0.5)) @ Vu.T
    del V, Ve, Vu

    # full ERI rank (CD rank) in float64 before the float32 RI transform
    H = torch.zeros((naux, naux), dtype = torch.float64, device = device)
    for a0 in range(0, norb, rank_ao_block):
        tile = A_ab_np[a0:a0 + rank_ao_block]
        tile = np.ascontiguousarray(tile.transpose(2, 0, 1), dtype = np.float64)
        ao_pairs = torch.from_numpy(tile.reshape(naux, -1)).to(device)
        H += ao_pairs @ ao_pairs.T
        del ao_pairs, tile
    G = V_inv_half @ H @ V_inv_half
    del H
    ev_eri = torch.linalg.eigvalsh(G)
    lam_eri = ev_eri.abs().max()
    n_cd = (ev_eri.abs() >= 1.0e-4 * lam_eri).sum().item()
    del G, ev_eri, lam_eri
    V_inv_half = V_inv_half.to(dtype)

    # Deterministic RI targets for the common amplitude factors. Convert and
    # upload only the AO integral tile needed by each contraction.
    BC_o_fit = ntheta_empty((naux, nocc, norb), dtype2, device, True)
    half_transform_ao_ri(A_ab_np, V_inv_half, Cocc_sel, Cvir_sel, BC_o_fit, None, rank_ao_block)
    B_l_Q_ov = ntheta_empty((naux, nocc, nvir), dtype2, device, True)
    for Q0, Q1, BC_o in Prefetch((BC_o_fit,), naux, aux_block):
        B_l_Q_ov[Q0:Q1] = BC_o @ Cvir_sel
        del BC_o
    del BC_o_fit, Cocc_sel, Cvir_sel
    print("\n RI matrix time:  %.6f s" % (time.time() - t_), flush = True)

    # ---- sRI ----
    t_ = time.time()

    # get R
    ntheta = inp.ntheta
    rng_sri = torch.Generator(device = device)
    rng_sri.manual_seed(seed_1)
    theta_P = torch.randint(0, 2, (ntheta, naux), dtype = dtype, device = device, generator = rng_sri)
    theta_P = 2.0 * theta_P - 1.0
    L_A = theta_P @ V_inv_half
    del theta_P

    # Build the sampled half-transforms from CPU AO tiles.
    RC_o_a = ntheta_empty((ntheta, nocc, norb), dtype, device, inp.cpu_offload)
    RC_v_a = ntheta_empty((ntheta, norb, nvir), dtype, device, inp.cpu_offload)
    half_transform_ao_ri(A_ab_np, L_A, Cocc, Cvir, RC_o_a, RC_v_a, rank_ao_block)
    del L_A
    if not inp.flag_ccsd_t:
        del A_ab_np, V_inv_half
    Rov_ph_a = ntheta_empty((ntheta, nocc, nvir), dtype, device, inp.cpu_offload)
    xchunk_ab = max(1, min(1024, int(2.0e8 / (norb * norb * 8))))
    for s, e, RC_o in Prefetch((RC_o_a,), ntheta, xchunk_ab):
        Rov_ph_a[s:e] = RC_o @ Cvir
        del RC_o
    print(" sRI matrix time: %.6f s" % (time.time() - t_), flush = True)
    print("")

    del epsilon
    adaptive_thc_rank = use_adaptive_thc_rank(inp, fixed_rank = inp.flag_ccsd_t)

    # ---- THC ----
    t_ = time.time()
    thc_fit_reg = 1.0e-6
    nov = nocc * nvir
    n_thc = min(nov, naux, 2 * n_cd)
    po, hv, M_KL = ls_thc_eri(B_l_Q_ov, n_thc, inp.rcond_g,
                                niter = 200, tol = 1.0e-4, reg = thc_fit_reg,
                                diag = 1, line_search = 0)
    ninterp = po.shape[0]
    print(" THC time: %.6f s" % (time.time() - t_), flush = True)

    # Choose the chunk size for the solver stages.
    n_amp = min(nov, naux, max(1, 2 * n_cd))
    xchunk = auto_xchunk(inp, max(ninterp, n_amp))
    inp.xchunk = xchunk
    print("\n naux =", naux, " n_cd =", n_cd, " ninterp =", ninterp, flush = True)
    print(" xchunk =", xchunk, "\n", flush = True)

    if device.type == "cuda" and nov > 512:
        print(" MP2 subspace: integral columns, Gram and back-projection on GPU, Cholesky correction and eigensolve on CPU", flush = True)
    elif device.type == "cuda":
        print(" MP2 subspace: direct denominators and eigendecomposition on CPU", flush = True)

    # Construct the shared factors and initialize the MP2 core.
    def compute_common_factors(B_l_Q_ov, *, adaptive, rank_limit):
        # Blocked deterministic T2 intermediates; CPU caches avoid cubic GPU storage
        itemsize = torch.empty((), dtype = dtype2).element_size()
        n_amp = rank_limit
        # Trial relative Frobenius tolerances for energy-only calculations.
        mp2_tol, ri_tol = 0.05, 0.15

        def gpu_workspace(block):
            return 9.0 * block * n_amp * n_amp * itemsize

        def pow2_below(v):
            block = 1
            while 2 * block <= v:
                block *= 2
            return block

        def complete_pairs():
            xo = torch.zeros((nov, nocc), dtype = dtype2, device = device)
            yv = torch.zeros((nov, nvir), dtype = dtype2, device = device)
            pair = torch.arange(nov, device = device)
            xo[pair, pair // nvir] = 1.0
            yv[pair, pair % nvir] = 1.0
            return xo, yv

        def overlap_eigenpairs(xo, yv):
            x, y = xo.double(), yv.double()
            overlap = (x @ x.T) * (y @ y.T)
            return torch.linalg.eigh(0.5 * (overlap + overlap.T))

        def mp2_projection(xo, yv, block):
            c_amp4 = c_amp.reshape(nocc, nvir, eps_amp.numel())
            projected = torch.empty((xo.shape[0], eps_amp.numel()), dtype = dtype2, device = device)
            mode_block = eps_amp.numel()
            if c_amp.device != projected.device:
                mode_block = max(1, min(mode_block, (512 << 20) // (nov * itemsize)))
            for p0 in range(0, eps_amp.numel(), mode_block):
                p1 = min(p0 + mode_block, eps_amp.numel())
                modes = c_amp4[:, :, p0:p1].to(device)
                for start in range(0, xo.shape[0], block):
                    stop = min(start + block, xo.shape[0])
                    projected[start:stop, p0:p1] = torch.einsum('Xi, Xa, iaP->XP',
                                                                xo[start:stop], yv[start:stop], modes)
                del modes
            return projected

        def trial_projection(xo, yv):
            values, vectors = overlap_eigenpairs(xo, yv)
            keep = values >= inp.rcond_g
            # Whiten the retained overlap modes to measure an orthogonal projection.
            whiten = (vectors[:, keep] * values[keep].rsqrt()).T
            projected = whiten @ mp2_projection(xo, yv, min(64, xo.shape[0])).double()
            orthogonal_core = (projected * eps_amp[None, :]) @ projected.T
            mp2_loss = (1.0 - orthogonal_core.square().sum(dtype = torch.float64)
                        / mp2_norm_sq.clamp_min(torch.finfo(torch.float64).tiny)).clamp_min(0).sqrt().item()
            if mp2_norm_sq.item() == 0.0:
                mp2_loss = 0.0

            ri_norm_sq = torch.zeros((), dtype = torch.float64, device = device)
            ri_projected_sq = torch.zeros((), dtype = torch.float64, device = device)
            for start in range(0, naux, aux_block):
                stop = min(start + aux_block, naux)
                ri = U_P[:, :, n_mp2 + start:n_mp2 + stop].to(device, non_blocking = True)
                ri_norm_sq += ri.square().sum(dtype = torch.float64)
                ri_projection = whiten @ torch.einsum('Xi, Xa, iaQ->XQ', xo, yv, ri).double()
                ri_projected_sq += ri_projection.square().sum(dtype = torch.float64)
                del ri, ri_projection
            ri_loss = (1.0 - ri_projected_sq / ri_norm_sq).clamp_min(0).sqrt().item() if ri_norm_sq.item() > 0 else 0.0
            return mp2_loss, ri_loss, whiten, orthogonal_core

        # initialize T_KL
        t_amp = time.time()

        eps_amp, c_amp, ref_bound = mp2_pair_spectrum(po, hv, M_KL, eo, ev, rank_limit, dtype2)
        eps_amp = eps_amp.to(device)
        print(" initialize MP2 subspace time: %.6f s" % (time.time() - t_amp), flush = True)

        whiten = orthogonal_core = None
        if adaptive:
            magnitudes, order = torch.sort(eps_amp.abs(), descending = True)
            squared = magnitudes.to(torch.float64).square()
            tail = squared.flip(0).cumsum(0).flip(0)
            mp2_norm_sq = tail[0]
            # Keep the original MP2 target cutoff for the fixed-rank fit.
            mp2_targets = max(1, int(torch.count_nonzero(tail > (mp2_tol / 4) ** 2 * mp2_norm_sq)))
            print(" amplitude rank fit: rank %d, MP2 tol %.3g, RI tol %.3g" % (n_amp, mp2_tol, ri_tol), flush = True)

        if n_amp == nov:
            # The linear rank budget already covers every occupied-virtual pair.
            xo, yv = complete_pairs()
            print(" amplitude joint basis: complete separable pairs", flush = True)
        else:
            n_mp2 = mp2_targets if adaptive else eps_amp.numel()
            n_fit = n_mp2 + naux
            fit_shape = (n_fit, nocc, nvir) if device.type == 'cuda' else (nocc, nvir, n_fit)
            try:
                U_P = torch.empty(fit_shape, dtype = dtype2, pin_memory = device.type == 'cuda')
            except Exception:
                U_P = torch.empty(fit_shape, dtype = dtype2)
            if device.type == 'cuda':
                U_P = U_P.permute(1, 2, 0)

            # Give MP2 and RI unit group weight. The adaptive fit also weights MP2 modes by |eigenvalue|.
            if adaptive:
                weights = magnitudes[:n_mp2].cpu()
                weights = weights / torch.linalg.vector_norm(weights).clamp_min(torch.finfo(dtype2).tiny)
                mode_order = order[:n_mp2].to(c_amp.device)
                U_P[:, :, :n_mp2] = c_amp[:, mode_order].reshape(nocc, nvir, n_mp2).cpu() * weights
            else:
                U_P[:, :, :n_mp2] = c_amp.reshape(nocc, nvir, n_mp2).cpu() / np.sqrt(n_mp2)
            ri_host = B_l_Q_ov if isinstance(B_l_Q_ov, torch.Tensor) else B_l_Q_ov.data
            for Q0 in range(0, naux, xchunk):
                Q1 = min(Q0 + xchunk, naux)
                U_P[:, :, n_mp2 + Q0:n_mp2 + Q1].copy_(ri_host[Q0:Q1].permute(1, 2, 0))
            del ri_host
            norm = torch.linalg.vector_norm(U_P[:, :, n_mp2:n_mp2 + naux])
            if norm > 0:
                U_P[:, :, n_mp2:n_mp2 + naux] /= norm
            del norm

            initializer = None
            if adaptive and U_P.device.type == 'cpu' and device.type == 'cuda':
                initializer = make_amplitude_cp_initializer(U_P, device)
            xo, yv = cp_projectors(U_P, n_amp, niter = 200, tol = 1.0e-4, reg = thc_fit_reg, device = device, initializer = initializer)
            xo, yv, n_amp = normalize_amplitude_factors(xo, yv, n_amp)
            if adaptive:
                mp2_loss, ri_loss, whiten, orthogonal_core = trial_projection(xo, yv)
                print(" amplitude rank trial %d: MP2 residual %.4g, RI residual %.4g" % (n_amp, mp2_loss, ri_loss), flush = True)
                if not (mp2_loss + ref_bound <= mp2_tol and ri_loss <= ri_tol):
                    print(" amplitude rank limit reached before both fit tolerances were met", flush = True)
            del initializer, U_P
            print(" amplitude joint basis: MP2 / RI = %d / %d" % (n_mp2, naux), flush = True)

        if whiten is None:
            ev_S, evec_S = overlap_eigenpairs(xo, yv)
            if inp.m_debug:
                keep_Samp = (ev_S >= inp.rcond_g).sum().item()
                print(" S_amp eig min/max = %.3e %.3e  kept = %d/%d" %
                    (ev_S[0].item(), ev_S[-1].item(), keep_Samp, n_amp), flush = True)
            keep = ev_S >= inp.rcond_g
            if not torch.any(keep):
                raise RuntimeError("Ground-state amplitude basis has no usable overlap modes")
            whiten = (evec_S[:, keep] * ev_S[keep].rsqrt()).T
            del ev_S, evec_S, keep

        O_amp = (xo @ po.T) * (yv @ hv.T)
        M_amp = O_amp @ M_KL @ O_amp.T
        del O_amp

        if inp.ninterp_block > 0:
            ninterp_block = min(inp.ninterp_block, n_amp)
        elif device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            chunk_bytes = 16.0 * xchunk * n_amp * n_amp * itemsize
            diis_bytes = 2.0 * (inp.diis_max_count + 1) * (nvir * nocc + n_amp * n_amp) * itemsize
            live_bytes = 16.0 * n_amp * n_amp * itemsize
            reserve_bytes = chunk_bytes + diis_bytes + live_bytes
            target_bytes = max(0.0, inp.ninterp_mem_frac * (free_bytes - reserve_bytes))
            block = pow2_below(n_amp)
            while block > 1 and gpu_workspace(block) > target_bytes:
                block //= 2
            ninterp_block = block
        else:
            ninterp_block = min(64, n_amp)
        ninterp_block = max(1, min(n_amp, ninterp_block))
        inp.ninterp_block = ninterp_block
        print(" THC block: KL = %d" % ninterp_block, flush = True)

        # Least-squares MP2 core and the orbital-gap spectrum on the same overlap modes.
        if orthogonal_core is None:
            projected = whiten @ mp2_projection(xo, yv, ninterp_block).double()
            orthogonal_core = (projected * eps_amp[None, :]) @ projected.T
            del projected
        T_KL = (whiten.T @ orthogonal_core @ whiten).to(dtype2)
        T_KL = 0.5 * (T_KL + T_KL.T)
        gaps, rotation = sylvester_spectrum(xo, yv, eo, ev, whiten.T)
        sylvester_vectors = (whiten.T @ rotation).to(dtype2)
        sylvester_gaps = gaps.to(dtype2)
        del eps_amp, c_amp, whiten, orthogonal_core, gaps, rotation
        print(" amplitude THC rank n_amp = %d" % n_amp, flush = True)
        print(" THC for t2 time: %.6f s" % (time.time() - t_amp), flush = True)
        return xo, yv, T_KL, sylvester_vectors, sylvester_gaps, M_amp, n_amp, ninterp_block

    amp_rank_limit = n_amp
    xo, yv, T_KL, sylvester_vectors, sylvester_gaps, M_amp, n_amp, ninterp_block = compute_common_factors(B_l_Q_ov, adaptive = adaptive_thc_rank, rank_limit = amp_rank_limit)
    del B_l_Q_ov

    try:
        estimate_memory_usage(inp, norb, ninterp, n_amp, nocc, nvir, ntheta, inp.diis_max_count, naux,
                              mp2_on_host = device.type == "cuda", rank_ao_block = rank_ao_block, amp_rank_limit = amp_rank_limit, ncore = ncore)
    except Exception as e:
        print(" [memory estimate skipped: %s]" % e, flush = True)

    # ---- initial amplitudes ----
    t_ = time.time()

    # t1
    t1 = torch.zeros((nvir, nocc), dtype = dtype, device = device)

    # T1-transformed R (Roo/Rvo/Rvv refreshed each iteration; Rov is static)
    Roo_ph_a = ntheta_zeros((ntheta, nocc, nocc), dtype, device, inp.cpu_offload)
    Rvo_ph_a = ntheta_zeros((ntheta, nvir, nocc), dtype, device, inp.cpu_offload)
    Rvv_ph_a = ntheta_zeros((ntheta, nvir, nvir), dtype, device, inp.cpu_offload)

    # T2 exchange density and the bare ovov correction in the amplitude basis
    D_amp = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
    F_ovov_correction = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
    for _, _, Rov in Prefetch((Rov_ph_a,), ntheta, xchunk):
        A_amp = torch.matmul(torch.matmul(xo, Rov.to(dtype2)), yv.T)
        D_amp += torch.sum(A_amp * A_amp.transpose(1, 2), dim = 0)
        P_ov = A_amp.diagonal(dim1 = 1, dim2 = 2).contiguous()
        F_ovov_correction.addmm_(P_ov.T, P_ov)
        del A_amp, P_ov, Rov
    F_ovov_correction.mul_(-1.0 / ntheta).add_(M_amp)

    def compute_correlation_energy(t1, T_KL):
        t1 = t1.to(dtype2)
        EJ = 0.0
        EK = 0.0

        # t2_J
        EJ += torch.sum(T_KL * M_amp)
        # t2_K
        EK += torch.sum(T_KL * D_amp)
        EK /= ntheta

        # t1_J
        tmp0 = hv @ t1
        tmp1 = torch.sum(po * tmp0, axis = 1)
        EJ += torch.sum(tmp1 @ M_KL @ tmp1)
        # t1_K
        tmp2 = po @ tmp0.T
        EK += torch.sum(tmp2 * M_KL * tmp2.T)

        if m_debug:
            print(" EJ: %.6f a.u." % EJ.item(), flush = True)
            print(" EK: %.6f a.u." % EK.item(), flush = True)
            print("", flush = True)

        return 2.0 * EJ - EK

    def compute_F(t1, Roo_ph_a, Rvo_ph_a, Rvv_ph_a, dtype, device):
        # initialize
        Foo_hat = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        Fov_hat = torch.zeros((nocc, nvir), dtype = dtype, device = device)
        Fvo_hat = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        Fvv_hat = torch.zeros((nvir, nvir), dtype = dtype, device = device)

        for _, _, Rov, Rvo, Roo, Rvv in Prefetch(
            (Rov_ph_a, Rvo_ph_a, Roo_ph_a, Rvv_ph_a), ntheta, xchunk):

            tmp1 = torch.einsum('xia, ai->x', Rov, t1)
            tmp2 = t1 @ Rov
            tmp3 = t1 @ Roo

            Foo_hat += 2.0 * torch.einsum('x, xij->ij', tmp1, Roo) - torch.bmm(Rov, tmp3).sum(0)
            Fov_hat += 2.0 * torch.einsum('x, xib->ib', tmp1, Rov) - torch.bmm(Rov, tmp2).sum(0)
            Fvo_hat += 2.0 * torch.einsum('x, xai->ai', tmp1, Rvo) - torch.bmm(Rvv, tmp3).sum(0)
            Fvv_hat += 2.0 * torch.einsum('x, xab->ab', tmp1, Rvv) - torch.bmm(Rvv, tmp2).sum(0)

        Foo_hat /= ntheta
        Fov_hat /= ntheta
        Fvo_hat /= ntheta
        Fvv_hat /= ntheta

        Foo_hat += torch.diag(eo)
        Fvv_hat += torch.diag(ev)
        Fvo_hat -= Dai * t1

        if m_debug:
            print("\n Foo_hat:\n", Foo_hat.cpu().numpy(), flush = True)
            print("\n Fov_hat:\n", Fov_hat.cpu().numpy(), flush = True)
            print("\n Fvo_hat:\n", Fvo_hat.cpu().numpy(), flush = True)
            print("\n Fvv_hat:\n", Fvv_hat.cpu().numpy(), flush = True)
            print("", flush = True)

        return Foo_hat, Fov_hat, Fvo_hat, Fvv_hat

    def update_t1(t1, T_KL, Roo_ph_a, Rvv_ph_a, Fov_hat, Fvo_hat, dtype, device):
        t1 = t1.to(dtype2)
        Fov_hat = Fov_hat.to(dtype2)

        # initialize
        omega_G = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        omega_H = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        omega_I = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        omega_J = torch.zeros((nvir, nocc), dtype = dtype2, device = device)

        omega_J += Fvo_hat.to(dtype2)

        # J
        tmp1 = yv @ Fov_hat.T
        tmp2 = torch.sum(xo * tmp1, axis = 1)
        tmp3 = xo @ tmp1.T
        tmp_I_inter = 2.0 * torch.diag(T_KL @ tmp2) - tmp3 * T_KL.T
        omega_I += yv.T @ tmp_I_inter @ xo

        # K
        for _, _, Rov, Rvv, Roo in Prefetch((Rov_ph_a, Rvv_ph_a, Roo_ph_a), ntheta, xchunk):
            Rov, Rvv, Roo = [q.to(dtype2) for q in (Rov, Rvv, Roo)]
            Tmp0 = xo @ Rov
            Tmp1 = torch.einsum('xWa, Wa->xW', Tmp0, yv)
            Tmp2 = (Tmp0 @ yv.T).transpose(1, 2)
            Yvo_J_pre = Tmp1 @ T_KL.T
            Yvo_K_pre = (Tmp2 * T_KL[None]).transpose(1, 2) @ xo
            Yvo = 2.0 * torch.einsum('Wi, Wc, xW->xci', xo, yv, Yvo_J_pre) - (Yvo_K_pre.transpose(1, 2) @ yv).transpose(1, 2)
            omega_G += torch.bmm(Rvv, Yvo).sum(0)
            omega_H -= torch.bmm(Yvo, Roo).sum(0)
        omega_G /= ntheta
        omega_H /= ntheta

        # sum up
        omega = omega_G + omega_H + omega_I + omega_J

        if m_debug:
            print("\n omega_G:\n", omega_G.cpu().numpy(), flush = True)
            print("\n omega_H:\n", omega_H.cpu().numpy(), flush = True)
            print("\n omega_I:\n", omega_I.cpu().numpy(), flush = True)
            print("\n omega_J:\n", omega_J.cpu().numpy(), flush = True)
            print("\n omega:\n", omega.cpu().numpy(), flush = True)
            print("\n t1_update:\n", (t1 + omega / Dai).cpu().numpy(), flush = True)
            print("", flush = True)

        return (t1 + omega / Dai).to(dtype), omega.to(dtype)

    # torch.compile the chunk body once per solve
    compiled_chunk = {}
    # chunk_body: one x-slice of the doubles residual (pure function of its
    # tensor args, so a single compiled copy is reused on all iterations)
    def chunk_body(Tt_KL, xo, yv,
                   W_oo_pt_p, W_vv_ht_h, T_KL, T_WW,
                   w_ab, w_cd, Roo, Rov, Rvo, Rvv, Rm, Rp):

        ##### with it_y #####
        ### minus ###
        tmp1_Roo_ph = Rov @ Rm
        tmp1_Rvv_ph = Rm @ Rov

        # Tt_A
        tmp1_pRp = xo @ tmp1_Roo_ph.transpose(1, 2) @ xo.T
        tmp1 = W_vv_ht_h * tmp1_pRp
        T_tmp1 = T_KL @ tmp1.transpose(1, 2)
        Tt_KL -= w_ab * (tmp1 @ T_tmp1).sum(0)

        # Tt_C
        tmp2_pRp = torch.matmul(torch.matmul(yv, tmp1_Rvv_ph), yv.T)
        tmp2 = W_oo_pt_p * tmp2_pRp
        Tt_KL -= w_cd * 0.5 * (tmp2 @ T_tmp1).sum(0)
        del T_tmp1, tmp2, tmp1

        tmp3 = (tmp1_pRp * tmp2_pRp).sum(0)
        Tt_KL -= w_cd * 0.5 * tmp3 @ T_WW
        del tmp1_pRp, tmp2_pRp, tmp3, tmp1_Rvv_ph

        # Tt_D
        RNR_ov = tmp1_Roo_ph @ Rov
        del tmp1_Roo_ph

        tmp4_pRp = torch.sum(xo * torch.matmul(yv, Rm), axis = 2)

        tmp6_pRp = yv @ RNR_ov.transpose(1, 2) @ xo.T
        tmp6 = xo.T @ (tmp6_pRp * T_KL)
        del tmp6_pRp, RNR_ov
        tmp6 = yv @ (tmp6 @ yv).transpose(1, 2)
        tmp6 = torch.einsum('Wi, xWi->xW', xo, tmp6)
        Tt_KL -= w_cd * 0.5 * (tmp4_pRp.T @ tmp6)
        del tmp6, tmp4_pRp

        ### plus ###
        tmp1_Roo_ph = Rov @ Rp
        tmp1_Rvv_ph = Rp @ Rov

        # Tt_A
        tmp1_pRp = xo @ tmp1_Roo_ph.transpose(1, 2) @ xo.T
        tmp1 = W_vv_ht_h * tmp1_pRp
        T_tmp1 = T_KL @ tmp1.transpose(1, 2)
        Tt_KL += w_ab * (tmp1 @ T_tmp1).sum(0)

        # Tt_C
        tmp2_pRp = torch.matmul(torch.matmul(yv, tmp1_Rvv_ph), yv.T)
        tmp2 = W_oo_pt_p * tmp2_pRp
        Tt_KL += w_cd * 0.5 * (tmp2 @ T_tmp1).sum(0)
        del T_tmp1, tmp2, tmp1

        tmp3 = (tmp1_pRp * tmp2_pRp).sum(0)
        Tt_KL += w_cd * 0.5 * tmp3 @ T_WW
        del tmp1_pRp, tmp2_pRp, tmp3, tmp1_Rvv_ph

        # Tt_D
        RNR_ov = tmp1_Roo_ph @ Rov
        del tmp1_Roo_ph

        tmp4_pRp = torch.sum(xo * torch.matmul(yv, Rp), axis = 2)
        tmp6_pRp = yv @ RNR_ov.transpose(1, 2) @ xo.T
        tmp6 = xo.T @ (tmp6_pRp * T_KL)
        del tmp6_pRp, RNR_ov
        tmp6 = yv @ (tmp6 @ yv).transpose(1, 2)
        tmp6 = torch.einsum('Wi, xWi->xW', xo, tmp6)
        Tt_KL += w_cd * 0.5 * (tmp4_pRp.T @ tmp6)
        del tmp6, tmp4_pRp

        ##### without it_y #####
        # Tt_A
        tmp1_pRp = xo @ Roo.transpose(1, 2) @ xo.T
        tmp1 = W_vv_ht_h * tmp1_pRp
        T_tmp1 = T_KL @ tmp1.transpose(1, 2)
        Tt_KL += w_ab * (tmp1 @ T_tmp1).sum(0)

        # Tt_B
        tmp2_pRp = torch.matmul(torch.matmul(yv, Rvv), yv.T)
        tmp2 = W_oo_pt_p * tmp2_pRp
        Tt_KL += w_ab * (torch.matmul(tmp2, T_KL) @ tmp2.transpose(1, 2)).sum(0)

        # Tt_C
        Tt_KL -= w_cd * (tmp2 @ T_tmp1).sum(0)
        del T_tmp1, tmp2, tmp1

        tmp3 = (tmp1_pRp * tmp2_pRp).sum(0)
        Tt_KL -= w_cd * tmp3 @ T_WW
        del tmp3, tmp1_pRp, tmp2_pRp

        # Tt_D
        tmp4_pRp = torch.sum(xo * torch.matmul(yv, Rvo), axis = 2)
        tmp5_pRp = torch.sum(xo * (yv @ Rov.transpose(1, 2)), axis = 2)
        Tt_KL += w_cd * 2.0 * (tmp4_pRp.T @ tmp5_pRp) @ T_WW

        tmp6_pRp = yv @ Rov.transpose(1, 2) @ xo.T
        tmp6 = xo.T @ (tmp6_pRp * T_KL)
        del tmp6_pRp
        tmp6 = yv @ (tmp6 @ yv).transpose(1, 2)
        tmp6 = torch.einsum('Wi, xWi->xW', xo, tmp6)
        Tt_KL -= w_cd * (tmp4_pRp.T @ tmp6)

        tmp7_pRp = 2.0 * (tmp5_pRp @ T_WW) - tmp6
        Tt_KL += w_cd * (tmp7_pRp.T @ tmp5_pRp) @ T_WW
        Tt_KL -= w_cd * 0.5 * (tmp7_pRp.T @ tmp6)

        # Tt_F with t1-dressed vo probes
        Tt_KL += w_ab * (tmp4_pRp.T @ tmp4_pRp)
        del tmp6, tmp7_pRp, tmp4_pRp, tmp5_pRp

        return Tt_KL

    # Form the unweighted projected doubles residual, using the original sample streams.
    def t2_residual(Tt_KL, T_KL, xo, yv, Foo_hat, Fvv_hat, Foo_hat_add,
                    Fvv_hat_add, Foo_hat_add_J, Fvv_hat_add_J, Foo_hat_add_K,
                    Fvv_hat_add_K, Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a,
                    Rvo_TKL_minus_a, Rvo_TKL_plus_a, compile_chunk):
        chunk_f = compiled_chunk.get('t2', chunk_body) if compile_chunk else chunk_body
        W_oo = xo @ xo.T
        W_vv = yv @ yv.T
        T_WW = T_KL.T @ (W_oo * W_vv)
        w_ab = 1.0 / ntheta
        w_cd = 2.0 * w_ab

        for _, _, Roo, Rov, Rvo, Rvv, Rm, Rp in Prefetch(
                (Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a), ntheta, xchunk):
            Roo, Rov, Rvo, Rvv, Rm, Rp = [q.to(dtype2) for q in (Roo, Rov, Rvo, Rvv, Rm, Rp)]
            tmp1 = yv @ Rov.transpose(1, 2) @ xo.T
            tmp2 = (xo.T @ (tmp1 * T_KL)) @ yv
            Foo_hat_add_K -= (Rov @ tmp2.transpose(1, 2)).sum(0)
            Fvv_hat_add_K += (tmp2.transpose(1, 2) @ Rov).sum(0)
            Tt_KL = chunk_f(Tt_KL, xo, yv, W_oo, W_vv, T_KL, T_WW, w_ab, w_cd, Roo, Rov, Rvo, Rvv, Rm, Rp)
            del tmp1, tmp2, Roo, Rov, Rvo, Rvv, Rm, Rp

        # Direct D ring with the full T2 core and the sampled integral moment.
        Tt_KL -= w_cd * (T_WW.T @ (D_amp.T @ T_WW))

        Foo_hat_add += Foo_hat_add_J + Foo_hat_add_K / ntheta
        Fvv_hat_add += Fvv_hat_add_J + Fvv_hat_add_K / ntheta
        if m_debug:
            print("\n Foo_hat_add:\n", Foo_hat_add.cpu().numpy(), flush = True)
            print("\n Fvv_hat_add:\n", Fvv_hat_add.cpu().numpy(), flush = True)
            print("", flush = True)

        tmp_v = W_oo * (yv @ (Fvv_hat.to(dtype2) + Fvv_hat_add) @ yv.T)
        tmp_o = W_vv * (xo @ (Foo_hat.to(dtype2) + Foo_hat_add).T @ xo.T)
        Tt_KL += 2.0 * (T_WW.T @ (tmp_v - tmp_o).T)
        return Tt_KL

    def update_t2(T_KL, Roo_ph_a, Rvo_ph_a, Rvv_ph_a,
        Rvo_TKL_minus_a, Rvo_TKL_plus_a, Foo_hat, Fvv_hat, po, hv, xo, yv,
        Rov_ph_a, dtype, device, dtype2):

        # F_add
        Foo_hat_add = torch.zeros((nocc, nocc), dtype = dtype2, device = device)
        Fvv_hat_add = torch.zeros((nvir, nvir), dtype = dtype2, device = device)

        Foo_hat_add_J = torch.zeros((nocc, nocc), dtype = dtype2, device = device)
        Foo_hat_add_K = torch.zeros((nocc, nocc), dtype = dtype2, device = device)
        Fvv_hat_add_J = torch.zeros((nvir, nvir), dtype = dtype2, device = device)
        Fvv_hat_add_K = torch.zeros((nvir, nvir), dtype = dtype2, device = device)

        # F_add_J (direct, via M_KL projected into the amplitude basis)
        tmp_A = hv @ yv.T
        tmp_C = po @ xo.T
        tmp_E = tmp_A * tmp_C
        Hf = (M_KL @ tmp_E) @ T_KL
        Foo_hat_add_J += 2.0 * po.T @ ((tmp_A * Hf) @ xo)
        Hg = (M_KL @ (tmp_E @ T_KL)) * tmp_C
        Fvv_hat_add_J -= 2.0 * yv.T @ Hg.T @ hv

        # accumulate A-F in dtype2
        Tt_KL = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)

        # compile only when the rank is large enough to amortize the ~10-20 s compile cost
        do_compile = inp.use_compile and device.type == 'cuda' and n_amp >= inp.compile_min_ninterp

        # per-chunk compile cache for the eager residual path
        if do_compile:
            if 't2' not in compiled_chunk:
                try:
                    compiled_chunk['t2'] = torch.compile(chunk_body)
                except Exception as e:
                    print(" update_t2: torch.compile unavailable (%s), keeping eager" % e, flush = True)
                    compiled_chunk['t2'] = chunk_body

        # compile the whole residual when all six R tensors are GPU-resident
        resident = (device.type == 'cuda' and all(isinstance(b, torch.Tensor) and b.is_cuda
                        for b in (Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a)))
        if resident and do_compile and not m_print:
            if 't2res' not in compiled_chunk:
                try:
                    compiled_chunk['t2res'] = torch.compile(t2_residual)
                except Exception as e:
                    print(" update_t2: whole-residual compile unavailable (%s), using per-chunk eager" % e, flush = True)
                    compiled_chunk['t2res'] = t2_residual
            fn = compiled_chunk['t2res']
            Tt_KL = fn(
                Tt_KL, T_KL, xo, yv,
                Foo_hat, Fvv_hat,
                Foo_hat_add, Fvv_hat_add, Foo_hat_add_J, Fvv_hat_add_J,
                Foo_hat_add_K, Fvv_hat_add_K,
                Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a,
                Rvo_TKL_minus_a, Rvo_TKL_plus_a, False)
        else:
            Tt_KL = t2_residual(
                Tt_KL, T_KL, xo, yv, Foo_hat, Fvv_hat, Foo_hat_add, Fvv_hat_add,
                Foo_hat_add_J, Fvv_hat_add_J, Foo_hat_add_K, Fvv_hat_add_K,
                Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a,
                do_compile)

        # Replace the bare sRI contribution to F with its THC projection
        Tt_KL += F_ovov_correction
        projected = sylvester_vectors.T @ (0.5 * (Tt_KL + Tt_KL.T)) @ sylvester_vectors
        delta = solve_sylvester(projected, sylvester_gaps)
        if m_debug:
            # The retained Sylvester coordinates are orthonormal in the pair metric.
            dt2 = torch.linalg.vector_norm(delta, dtype = torch.float64) / (nocc * nvir)
            print(" T2 update rms: %.4e" % dt2.item(), flush = True)
        T_KL = T_KL + sylvester_vectors @ delta @ sylvester_vectors.T

        return T_KL, Foo_hat_add.to(dtype), Fvv_hat_add.to(dtype)

    # F
    Foo_hat = torch.zeros((nocc, nocc), dtype = dtype, device = device)
    Fov_hat = torch.zeros((nocc, nvir), dtype = dtype, device = device)
    Fvo_hat = torch.zeros((nvir, nocc), dtype = dtype, device = device)
    Fvv_hat = torch.zeros((nvir, nvir), dtype = dtype, device = device)

    Foo_hat_add = torch.zeros((nocc, nocc), dtype = dtype, device = device)
    Fvv_hat_add = torch.zeros((nvir, nvir), dtype = dtype, device = device)

    # ---- MP2 ----
    t_ = time.time()
    ec = compute_correlation_energy(t1, T_KL)
    ec_ccsd = ec
    print(" ec: %.6f a.u." % ec.item(), flush = True)
    print(" MP2 time:  %.6f s" % (time.time() - t_), flush = True)

    # ---- THC-sRI-CCSD iterations ----
    t_ = time.time()
    
    t_all = torch.empty((0, nvir * nocc), dtype = dtype, device = device)
    e_all = torch.empty((0, nvir * nocc), dtype = dtype, device = device)

    converged = False
    diis_disabled_after_failure = False

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    e_convergence = inp.e_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    print("\n starting THC-sRI-CCSD iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
    print(f" ninterp: {ninterp:4d}  ", f"ntheta: {ntheta:9d}  ", f"seed: {seed_index:11d}", flush = True)
    title = "  iter       E          dE         T rms   "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    # optional short profiler window for locating expensive CUDA operators
    # keep it off for normal runs because profiler overhead is substantial
    profile_enabled = os.environ.get("THC_PROFILE", "0") == "1"
    profile_start = int(os.environ.get("THC_PROFILE_START", "2"))
    profile_steps = int(os.environ.get("THC_PROFILE_STEPS", "2"))
    profile_ctx = None
    profile = None
    if profile_enabled and device.type == "cuda":
        try:
            profile_ctx = torch.profiler.profile(
                activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes = True,
                with_stack = True,
                profile_memory = False,
            )
        except Exception as e:
            print(" [profiler unavailable: %s]" % e, flush = True)

    # overlap CPU dec_T of the previous T_KL with GPU R/Fock/T1 work
    # keep the snapshot in pinned CPU memory, without an extra GPU KL copy
    dec_executor = None
    dec_future = None
    # the asynchronous worker is deliberately restricted to the all-CPU mode
    # hybrid dec_T launches GPU contractions and must run on the main CUDA
    # thread for now; this avoids cross-thread stream/allocator contention
    if (inp.async_cpu_dec_t and dec_t_mode(inp.cpu_dec_t) == 'cpu'
            and inp.cpu_offload and device.type == 'cuda'):
        xo_cpu = xo.detach().to('cpu')
        yv_cpu = yv.detach().to('cpu')
        dec_executor = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = 'thc-dec-t')

        def run_cpu_dec_t(ready, T_cpu, seed):
            ready.synchronize()
            return dec_T(T_cpu, xo_cpu, yv_cpu, seed)

        def submit_cpu_dec_t(T_src, seed):
            try:
                T_cpu = torch.empty_like(T_src, device = 'cpu', pin_memory = True)
                T_cpu.copy_(T_src.detach(), non_blocking = True)
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(device))
            except Exception:
                T_cpu = T_src.detach().to('cpu')
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(device))
            return dec_executor.submit(run_cpu_dec_t, ready, T_cpu, seed)

        dec_future = submit_cpu_dec_t(T_KL, seed_2)

    for i in range(1, maxiter + 1):
        if profile_ctx is not None and i == profile_start:
            profile = profile_ctx.__enter__()
        diis_active = flag_diis and diis_max_count >= 2 and i >= 4 and not diis_disabled_after_failure
        ec_old = ec
        t1_old = t1.clone()

        # integral transform
        Lam_p = Cvir - Cocc @ t1.T
        Lam_h = Cocc + Cvir @ t1

        # refresh Roo/Rvo/Rvv
        for s, e, RC_o, RC_v in Prefetch((RC_o_a, RC_v_a), ntheta, xchunk):
            Roo_ph_a[s:e] = RC_o @ Lam_h
            Rvv_ph_a[s:e] = Lam_p.T @ RC_v
            Rvo_ph_a[s:e] = Lam_p.T @ (RC_o.transpose(1, 2) + RC_v @ t1)

        # Fock
        Foo_hat, Fov_hat, Fvo_hat, Fvv_hat = compute_F(t1, Roo_ph_a, Rvo_ph_a, Rvv_ph_a, dtype, device)

        # update singles amplitudes
        t1, dt1 = update_t1(t1, T_KL, Roo_ph_a, Rvv_ph_a, Fov_hat, Fvo_hat, dtype, device)
        del dt1

        # dec_T samples are needed only by update_t2.  The asynchronous CPU
        # producer has overlapped this work with R refresh, Fock and T1
        if dec_future is not None:
            try:
                Rvo_TKL_minus_a, Rvo_TKL_plus_a = dec_future.result()
            except Exception as exc:
                print(" [async cpu dec_T failed; falling back to synchronous path: %s]" % exc, flush = True)
                dec_future = None
                Rvo_TKL_minus_a, Rvo_TKL_plus_a = dec_T(T_KL, xo, yv, seed_2)
        else:
            Rvo_TKL_minus_a, Rvo_TKL_plus_a = dec_T(T_KL, xo, yv, seed_2)

        # update doubles amplitudes
        T_KL, Foo_hat_add, Fvv_hat_add = update_t2(
            T_KL, Roo_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a,
            Foo_hat, Fvv_hat, po, hv, xo, yv,
            Rov_ph_a, dtype, device, dtype2)

        t1_raw = t1
        diis_applied = False
        if flag_diis and i == 4:
            print("  start DIIS", flush = True)
        if diis_active:
            t_all = torch.cat([t_all, t1.reshape(1, -1)], dim = 0)
            e_all = torch.cat([e_all, (t1 - t1_old).reshape(1, -1)], dim = 0)
            if len(t_all) >= 2:
                t_all, e_all, t_new = diis_cal(t_all, e_all, diis_max_count, dtype, device, dtype2, fallback_raw = False)
                if t_new is not None:
                    t1 = diis_factor * t1_raw + (1.0 - diis_factor) * t_new.reshape(nvir, nocc)
                    diis_applied = True
                del t_new

        ec_ccsd = compute_correlation_energy(t1, T_KL)
        finite_update = (torch.isfinite(ec_ccsd) & torch.isfinite(t1).all()).item()
        if not finite_update and diis_applied:
            t1 = t1_raw
            ec_ccsd = compute_correlation_energy(t1, T_KL)
            finite_update = (torch.isfinite(ec_ccsd) & torch.isfinite(t1).all()).item()
            if finite_update:
                print(" [ground-state DIIS disabled after nonfinite candidate; using raw update]", flush = True)
                diis_disabled_after_failure = True
                del t_all, e_all
        del t1_raw
        if not finite_update:
            raise FloatingPointError(f"Ground-state CCSD raw update is nonfinite at iteration {i}")
        ec = ec_old - ec_ccsd
        dt = torch.sqrt(torch.mean((t1 - t1_old) ** 2))
        del t1_old
        print("%4d  %11.6f %12.4e  %11.4e" %(i, ec_ccsd.item(), ec.item(), dt.item()), flush = True)
        if abs(dt) < r_convergence and abs(ec) < e_convergence:
            converged = True
            break
        ec = ec_ccsd

        if dec_executor is not None and i < maxiter:
            try:
                dec_future = submit_cpu_dec_t(T_KL, seed_2)
            except Exception as exc:
                print(" [async cpu dec_T submit failed; using synchronous path: %s]" % exc, flush = True)
                dec_executor.shutdown(wait = True)
                dec_executor = None
                dec_future = None

        if profile is not None and i >= profile_start + profile_steps - 1:
            profile.step()
            profile_ctx.__exit__(None, None, None)
            profile = None
            print("\n [profiler] CUDA operations for iterations %d-%d:" %
                  (profile_start, i), flush = True)
            events = profile_ctx  # retained only to keep the profiler result alive
            try:
                print(events.key_averages(group_by_stack_n = 5).table(
                    sort_by = "self_cuda_time_total", row_limit = 30), flush = True)
            except Exception as e:
                print(" [profiler report unavailable: %s]" % e, flush = True)

    del F_ovov_correction
    if dec_executor is not None:
        dec_executor.shutdown(wait = True)

    if profile is not None:
        profile_ctx.__exit__(None, None, None)
        print("\n [profiler] CUDA operations:" , flush = True)
        try:
            print(profile_ctx.key_averages(group_by_stack_n = 5).table(
                sort_by = "self_cuda_time_total", row_limit = 30), flush = True)
        except Exception as e:
            print(" [profiler report unavailable: %s]" % e, flush = True)

    print(separator, flush = True)

    if converged:
        print(" THC-sRI-CCSD equations converged in", i, "iterations!", flush = True)
    else:
        print(" THC-sRI-CCSD equations failed to converge within", maxiter, "iterations!", flush = True)

    e_ccsd = ec_ccsd + e_scf
    print("\n THC-sRI-CCSD correlation energy: %.6f a.u." % ec_ccsd.item(), flush = True)
    print(" total THC-sRI-CCSD energy:       %.6f a.u." % e_ccsd.item(), flush = True)
    print(" THC-sRI-CCSD equation time:      %.6f s" % (time.time() - t_), flush = True)

    print("", flush = True)
    print_amplitudes_t1(t1, name = "T")
    if m_print:
        print("\n t1:\n", t1.cpu().numpy(), flush = True)

    # CCSD(T) correction
    ec_ccsd_t = None
    if inp.flag_ccsd_t:
        t_t = time.time()
        # The perturbative triples denominator contains three orbital-pair gaps.
        laplace_scale = 2.6
        n_laplace = 8
        lt_rts = torch.tensor(
            [0.0034250, 0.0238627, 0.1023430, 0.2947359, 0.6736046, 1.3821837, 2.7133497, 5.4051090],
            dtype = dtype2, device = device) * laplace_scale
        lt_wts = torch.tensor(
            [0.0093035, 0.0390022, 0.1267465, 0.2692945, 0.5112993, 0.9512673, 1.8163835, 3.9522146],
            dtype = dtype2, device = device) * laplace_scale

        # Check the quadrature range.
        dmin = 2.0 * torch.min(- Dai)
        dmax = 2.0 * torch.max(- Dai)
        fmin = 0.1 / laplace_scale * dmin
        fmax = 400.0 / laplace_scale * dmax
        assert((dmin / dmax <= 4000).item() and (fmin <= 1.0).item() and (fmax >= 1.0).item())

        # Independent paired streams: integral 1/2 = seed_1/seed_3; amplitude 1/2 = seed_2/seed_4.
        seed_4 = seed_3 + 1
        rng_t = torch.Generator(device = device).manual_seed(seed_3)
        weights_t = torch.empty((ntheta, naux), dtype = dtype, device = device)
        for s in range(0, ntheta, xchunk):
            e = min(s + xchunk, ntheta)
            theta = 2.0 * torch.randint(0, 2, (e - s, naux), dtype = dtype, device = device, generator = rng_t) - 1.0
            weights_t[s:e] = theta @ V_inv_half
            del theta
        del V_inv_half, rng_t
        RC_o_t = ntheta_empty((ntheta, nocc, norb), dtype, device, inp.cpu_offload)
        RC_v_t = ntheta_empty((ntheta, norb, nvir), dtype, device, inp.cpu_offload)
        half_transform_ao_ri(A_ab_np, weights_t, Cocc, Cvir, RC_o_t, RC_v_t, rank_ao_block)
        del A_ab_np, weights_t
        samples_2 = [ntheta_empty((ntheta, *shape), dtype, device, inp.cpu_offload) for shape in ((nocc, nvir), (nocc, nocc), (nvir, nvir))]
        for s, e, Ro_t, Rv_t in Prefetch((RC_o_t, RC_v_t), ntheta, xchunk):
            samples_2[0][s:e] = Ro_t @ Cvir
            samples_2[1][s:e] = Ro_t @ Cocc
            samples_2[2][s:e] = Cvir.T @ Rv_t
            del Ro_t, Rv_t
        del RC_o_t, RC_v_t
        Tm1_a, Tp1_a = Rvo_TKL_minus_a, Rvo_TKL_plus_a
        Tm2_a, Tp2_a = dec_T(T_KL, xo, yv, seed_4)

        def compute_ccsd_t():
            # Each overlap costs O(nocc**2 * nvir + nocc**3); no orbital triples are stored.
            def moment_overlap(left, right):
                # Six paired permutations and the occupied-index r3 operator.
                permutations = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
                spin = (((0, 1, 2), 4.0), ((1, 2, 0), 1.0), ((2, 0, 1), 1.0), ((2, 1, 0), -2.0), ((0, 2, 1), -2.0), ((1, 0, 2), -2.0))
                overlaps = [[a @ b.transpose(-1, -2) for b in right] for a in left]
                value = torch.zeros(left[0].size(0), dtype = dtype, device = device)
                for q in permutations:
                    matrices = [overlaps[l][q[l]] for l in range(3)]
                    for h, coefficient in spin:
                        p = tuple(q[h[l]] for l in range(3))
                        mapping = tuple(p.index(q[l]) for l in range(3))
                        remaining = set(range(3))
                        term = torch.ones(left[0].size(0), dtype = dtype, device = device)
                        while remaining:
                            start = min(remaining)
                            remaining.remove(start)
                            product = matrices[start]
                            k = mapping[start]
                            while k != start:
                                remaining.remove(k)
                                product = product @ matrices[k]
                                k = mapping[k]
                            term = term * product.diagonal(dim1 = -2, dim2 = -1).sum(-1)
                        value += coefficient * term
                return value

            def compute_RMT(R1, M1, T1, R2, M2, T2):
                return moment_overlap((R1, M1, T1), (R2, M2, T2))

            def compute_tRR(R1, M1, T1, t1t, R2):
                return 0.5 * moment_overlap((R1, M1, T1), (R2, R2, t1t.expand(R1.size(0), -1, -1)))

            energy_a = torch.zeros((), dtype = dtype, device = device)
            energy_b = torch.zeros((), dtype = dtype, device = device)
            buffers = (RC_o_a, RC_v_a, *samples_2, Tm1_a, Tp1_a, Tm2_a, Tp2_a)
            for s, e, RC_o, RC_v, R2_x, R2oo_x, R2vv_x, Tm1_x, Tp1_x, Tm2_x, Tp2_x in Prefetch(buffers, ntheta, xchunk):
                R1_x = RC_o @ Cvir
                R1oo_x = RC_o @ Cocc
                R1vv_x = Cvir.T @ RC_v
                Tm1_x, Tp1_x = Tm1_x.transpose(1, 2), Tp1_x.transpose(1, 2)
                Tm2_x, Tp2_x = Tm2_x.transpose(1, 2), Tp2_x.transpose(1, 2)
                Mm1_x = Tm1_x @ R1vv_x.transpose(1, 2) - R1oo_x @ Tm1_x
                Mp1_x = Tp1_x @ R1vv_x.transpose(1, 2) - R1oo_x @ Tp1_x
                Mm2_x = Tm2_x @ R2vv_x.transpose(1, 2) - R2oo_x @ Tm2_x
                Mp2_x = Tp2_x @ R2vv_x.transpose(1, 2) - R2oo_x @ Tp2_x

                for it in range(n_laplace):
                    # Full virtual summation replaces the ordered-triple weights by 1/3.
                    # Four independent streams are paired: one sample average, not four.
                    w1 = - lt_wts[it] / ntheta / 3.0
                    expdov_half = torch.exp(0.5 * Dai.T * lt_rts[it]).to(dtype)
                    R1, R2 = R1_x * expdov_half, R2_x * expdov_half
                    Tm1, Tp1 = Tm1_x * expdov_half, Tp1_x * expdov_half
                    Tm2, Tp2 = Tm2_x * expdov_half, Tp2_x * expdov_half
                    Mm1, Mp1 = Mm1_x * expdov_half, Mp1_x * expdov_half
                    Mm2, Mp2 = Mm2_x * expdov_half, Mp2_x * expdov_half

                    energy_a += w1 * compute_RMT(R1, Mm1, Tm1, R2, Mm2, Tm2).sum()
                    energy_a += w1 * compute_RMT(R1, Mp1, Tp1, R2, Mp2, Tp2).sum()
                    energy_a -= w1 * compute_RMT(R1, Mm1, Tm1, R2, Mp2, Tp2).sum()
                    energy_a -= w1 * compute_RMT(R1, Mp1, Tp1, R2, Mm2, Tm2).sum()

                    t1t = t1.T * expdov_half
                    energy_b += w1 * compute_tRR(R1, Mp1, Tp1, t1t, R2).sum()
                    energy_b -= w1 * compute_tRR(R1, Mm1, Tm1, t1t, R2).sum()

            return energy_a, energy_b

        ec_ccsd_t_a, ec_ccsd_t_b = compute_ccsd_t()
        ec_ccsd_t = (ec_ccsd_t_a + ec_ccsd_t_b).item()
        print("\n THC-sRI-(T) correction:              %.6f a.u." % ec_ccsd_t, flush = True)
        print(" THC-sRI-CCSD(T) correlation energy:  %.6f a.u." % (ec_ccsd.item() + ec_ccsd_t), flush = True)
        print(" total THC-sRI-CCSD(T) energy:        %.6f a.u." % (e_ccsd.item() + ec_ccsd_t), flush = True)
        print(" THC-sRI-CCSD(T) correction time:     %.6f s" % (time.time() - t_t), flush = True)
        #print(" (T) doubles / singles: %.6f / %.6f a.u." % (ec_ccsd_t_a.item(), ec_ccsd_t_b.item()), flush = True)
        del samples_2, Tm1_a, Tp1_a, Tm2_a, Tp2_a, ec_ccsd_t_a, ec_ccsd_t_b

    # ---- outputs (dataclass) ----
    out = CCSDOutput(
        e_scf = e_scf,
        t1 = t1,
        T_KL = T_KL,
        e_ccsd = e_ccsd.item(),
        ec_ccsd_t = ec_ccsd_t,
        e_ccsd_t = None if ec_ccsd_t is None else e_ccsd.item() + ec_ccsd_t,
    )

    # ---- workspace for the multiplier/gradient solvers ----
    state = dict(
        mf = mf, nocc = nocc, nvir = nvir, nmo = nmo, o = o, v = v, ncore = ncore,
        C = C, Cocc = Cocc, Cvir = Cvir, Dai = Dai, eo = eo, ev = ev,
        t1 = t1, ntheta = ntheta, seed_index = seed_index,
        seed_1 = seed_1, seed_2 = seed_2, seed_3 = seed_3,
        po = po, hv = hv, M_KL = M_KL, ninterp = ninterp,
        xo = xo, yv = yv, T_KL = T_KL, n_amp = n_amp,
        S_amp = (xo @ xo.T) * (yv @ yv.T), M_amp = M_amp,
        Lam_p = Lam_p, Lam_h = Lam_h, RC_o_a = RC_o_a, RC_v_a = RC_v_a,
        sylvester_vectors = sylvester_vectors, sylvester_gaps = sylvester_gaps,
        Foo_hat = Foo_hat, Fov_hat = Fov_hat, Fvv_hat = Fvv_hat,
        Foo_hat_add = Foo_hat_add, Fvv_hat_add = Fvv_hat_add,
        Roo_ph_a = Roo_ph_a, Rov_ph_a = Rov_ph_a,
        Rvo_ph_a = Rvo_ph_a, Rvv_ph_a = Rvv_ph_a,
        Rvo_TKL_minus_a = Rvo_TKL_minus_a, Rvo_TKL_plus_a = Rvo_TKL_plus_a,
        xchunk = xchunk,
    )
    return out, state


# ======================================================================
# Singlet excited-state solver.
# ======================================================================

def mix_cis_guesses(guesses, nroot):
    if len(guesses) <= nroot:
        return guesses
    # Reproducible mixing gives each trial overlap with multiple CIS sectors.
    coefficients, _ = np.linalg.qr(np.random.default_rng(0).normal(size = (len(guesses), nroot)))
    mixed = []
    for root in range(nroot):
        vector = coefficients[0, root] * guesses[0]
        for index in range(1, len(guesses)):
            vector += coefficients[index, root] * guesses[index]
        mixed.append(vector)
    return mixed

def eom_cis_guesses(inp, state, singlet):
    target = state.get('singlet_target' if singlet else 'triplet_target')
    mf = state['mf']
    dtype = inp.dtype2
    device = inp.device
    nocc, nvir = state['nocc'], state['nvir']
    ncore = state['ncore']
    nov = nocc * nvir
    nguess = min(inp.nroot + (3 if inp.flag_davidson else 0), nov)
    if inp.flag_cis not in ('pyscf', 'self'):
        raise ValueError("flag_cis must be 'pyscf' or 'self'")
    use_tda = inp.flag_cis == 'pyscf' and state['nmo'] <= inp.cis_self_nmo
    use_pair_guesses = not use_tda and inp.flag_davidson and nguess == nov
    energies = np.empty(0)
    if use_tda:
        cis = tdscf.TDA(mf)
        cis.singlet = singlet
        cis.frozen = ncore
        cis.nstates = nguess
        energies, _ = cis.kernel()
        guesses = [x.T.reshape(-1).copy() for x, _ in cis.xy]
        del cis
    elif use_pair_guesses:
        gaps = (-state['Dai']).cpu().numpy().reshape(-1)
        order = np.argsort(gaps)
        energies = gaps[order]
        guesses = list(np.eye(nov, dtype = torch.empty((), dtype = dtype).numpy().dtype)[order])
    else:
        guesses = []

    use_internal_cis = not use_tda and not use_pair_guesses and nov > 1
    if use_internal_cis:
        # Store RI blocks for the matrix-free CIS solve.
        naux = mf.with_df.get_naoaux()
        B_oo = ntheta_empty((naux, nocc, nocc), dtype, device, inp.cpu_offload)
        B_vv = ntheta_empty((naux, nvir, nvir), dtype, device, inp.cpu_offload)
        B_ov = ntheta_empty((naux, nocc, nvir), dtype, device, inp.cpu_offload) if singlet else None
        C = torch.as_tensor(mf.mo_coeff, dtype = dtype, device = device)
        Cocc, Cvir = C[:, ncore:ncore + nocc], C[:, ncore + nocc:]
        norb = Cocc.size(0)
        block = max(1, min(inp.aux_block or 16, (128 << 20) // (8 * norb ** 2)))
        Q0 = 0
        for packed in mf.with_df.loop(blksize = block):
            B = torch.as_tensor(lib.unpack_tril(packed), dtype = dtype, device = device)
            Q1 = Q0 + len(packed)
            BCvir = B @ Cvir
            Cocc_B = Cocc.T @ B
            B_oo[Q0:Q1] = Cocc_B @ Cocc
            B_vv[Q0:Q1] = Cvir.T @ BCvir
            if B_ov is not None:
                B_ov[Q0:Q1] = Cocc_B @ Cvir
            Q0 = Q1
            del B, BCvir, Cocc_B
        if Q0 != naux:
            raise RuntimeError("Incomplete CIS RI auxiliary factors")
        del C, Cocc, Cvir

        def cis_matvec(vector):
            r1 = torch.as_tensor(vector.copy(), dtype = dtype, device = device).reshape(nvir, nocc)
            result = -state['Dai'] * r1
            buffers = (B_oo, B_vv, B_ov) if singlet else (B_oo, B_vv)
            for _, _, *factors in Prefetch(buffers, naux, block):
                Boo, Bvv = factors[:2]
                if singlet:
                    Bov = factors[2]
                    q = torch.einsum('Qia, ai->Q', Bov, r1)
                    result += 2.0 * torch.einsum('Q, Qia->ai', q, Bov)
                    result -= (Bvv @ r1 @ Boo.transpose(1, 2)).sum(0)
                else:
                    result -= 0.5 * (Bvv @ r1 @ Boo.transpose(1, 2) + Bvv.transpose(1, 2) @ r1 @ Boo).sum(0)
            return result.cpu().numpy().reshape(-1)

        np_dtype = torch.empty((), dtype = dtype).numpy().dtype
        operator = LinearOperator((nov, nov), matvec = cis_matvec, dtype = np_dtype)
        start = np.random.default_rng(0).normal(size = nov).astype(np_dtype) if inp.flag_davidson else np.ones(nov, dtype = np_dtype)
        energies, vectors = eigsh(operator, k = min(nguess, nov - 1), which = 'SA', v0 = start,
                           tol = inp.r_convergence, maxiter = 200)
        guesses = [column.copy() for column in vectors.T]
        del operator, vectors
        del B_oo, B_vv, B_ov

    if target is None:
        return guesses, energies, None, None
    if not inp.flag_davidson:
        raise ValueError("CIS targets require flag_davidson=True")
    requests = (target,) * inp.nroot if isinstance(target, str) else target
    if not isinstance(requests, (list, tuple)):
        requests = (requests,)
    if len(requests) != inp.nroot or not guesses:
        raise ValueError("Provide one target per requested root in the available CIS guesses")
    pool = np.asarray(guesses)
    power = np.abs(pool) ** 2
    norms = power.sum(axis = 1)
    excluded = {index - 1 for index in requests if isinstance(index, (int, np.integer))}
    if any(isinstance(request, str) for request in requests):
        mol = mf.mol
        if not mol.symmetry:
            raise ValueError("CIS irrep targets require molecular symmetry")
        irreps = {name.casefold(): (name, code) for name, code in zip(mol.irrep_name, mol.irrep_id)}
        mo_labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff)
        occupied = ncore + nocc
        pairs = symm.direct_prod(mo_labels[occupied:], mo_labels[ncore:occupied], groupname = mol.groupname).reshape(nov)
    references, masks, labels, selected = [], [], [], []
    for request in requests:
        if isinstance(request, str):
            name, code = irreps.get(request.strip().casefold(), (None, None))
            if name is None:
                raise ValueError(f"Unknown CIS target irrep {request!r}")
            mask = pairs == code
            eligible = np.flatnonzero((norms > 0.0) & (power[:, mask].sum(axis = 1) >= 0.5 * norms))
            index = next((i for i in eligible if i not in excluded and i not in selected), -1)
        elif isinstance(request, (int, np.integer)) and not isinstance(request, bool):
            index = request - 1
            mask, name = np.ones(nov, dtype = bool), None
        else:
            raise ValueError("CIS targets must be one-based root indices or irrep names")
        if not 0 <= index < len(pool) or index in selected or not np.isfinite(norms[index]) or norms[index] <= 0.0:
            raise ValueError(f"No distinct CIS target {request!r} among the {len(pool)} available guesses")
        selected.append(index)
        references.append(pool[index] / norms[index] ** 0.5)
        masks.append(mask)
        labels.append(f"CIS {index + 1} ({name})" if name else f"CIS {index + 1}")
    return guesses, energies, (np.stack(references), np.stack(masks), labels), selected

def davidson_root_selection(energies, coefficients, nroot, previous_energies, cross, *, debug, label, iteration,
                            target = None, singles_basis = None):
    # Coefficients and cross are in the orthonormalized Davidson space.
    normalized = coefficients.copy()
    norms = np.linalg.norm(normalized, axis = 0)
    finite = np.isfinite(energies) & np.isfinite(norms) & (norms > 0)
    normalized[:, finite] /= norms[finite]
    real = finite & (np.abs(energies.imag) < 1.0e-7 + 1.0e-5 * np.abs(energies.real))
    real_indices = np.flatnonzero(real)
    real_indices = real_indices[np.argsort(energies.real[real_indices])]
    matched = np.ones(nroot, dtype = bool)
    recovery = []

    if previous_energies is None and target is None:
        if len(real_indices) < nroot:
            raise RuntimeError(f"{label} Davidson subspace has too few real roots")
        selected = real_indices[:nroot]
        root_energies = energies.real[selected].copy()
    else:
        candidates = np.flatnonzero(finite)
        candidate_vectors = normalized[:, candidates]
        if target is None:
            overlap = cross @ candidate_vectors
            scores = np.abs(overlap)
            min_overlap = 0.5
            root_energies = previous_energies.copy()
        else:
            if not len(candidates):
                raise RuntimeError(f"{label} Davidson subspace has no finite Ritz candidates")
            singles = singles_basis @ candidate_vectors
            anchors = target[0] @ singles
            power = np.abs(singles) ** 2
            norm_sq = power.sum(axis = 0).clip(min = np.finfo(power.dtype).tiny)
            character = np.abs(anchors) / np.sqrt(norm_sq)
            irrep_weights = (target[1] @ power) / norm_sq
            strengths = np.abs(anchors)
            if cross is None:
                cross = target[0] @ singles_basis
                root_energies = energies.real[candidates[strengths.argmax(axis = 1)]].copy()
            else:
                root_energies = previous_energies.copy()
            overlap = cross @ candidate_vectors
            min_overlap = 10.0 * np.finfo(energies.real.dtype).eps
            overlap = np.where(np.abs(overlap) > min_overlap, overlap, anchors)
            eligible = (character >= 0.5) & (irrep_weights >= 0.5)
            continuity = np.abs(overlap)
            ranking = strengths
            if previous_energies is not None:
                # Continue a matched state, or reacquire it from the fixed CIS reference.
                continuing = continuity > 0.5
                previous_strength = np.abs(np.einsum('ij, ij->i', target[0] @ singles_basis, cross))
                eligible &= continuing | (strengths >= 0.5 * previous_strength[:, None])
                ranking = np.where(continuing, 1.0 + continuity, strengths)
            scores = np.where(eligible & real[candidates], ranking, -1.0)
            complex_scores = np.where(eligible & ~real[candidates], strengths, -1.0)
        # Unmatched slots let weak candidates lose to retaining the previous root.
        unmatched = np.full((nroot, nroot), min_overlap, dtype = scores.dtype)
        rows, columns = linear_sum_assignment(-np.concatenate((scores, unmatched), axis = 1))
        selected = np.full(nroot, -1, dtype = int)
        matched.fill(False)
        for root, column in zip(rows, columns):
            if column < len(candidates):
                index = candidates[column]
                if scores[root, column] > min_overlap:
                    phase = overlap[root, column]
                    length = scores[root, column] if target is None else np.abs(phase)
                    normalized[:, index] *= phase.conjugate() / length
                    if real[index]:
                        selected[root] = index
                        root_energies[root] = energies[index].real
                        matched[root] = True
                    else:
                        recovery.append((normalized[:, index].copy(), energies[index]))

            if target is not None:
                complex_column = int(np.argmax(complex_scores[root]))
                real_score = strengths[root, column] if matched[root] else min_overlap
                if complex_scores[root, complex_column] > real_score:
                    index = candidates[complex_column]
                    recovery.append((normalized[:, index].copy(), energies[index]))

            if debug and len(candidates):
                diagnostic = column if column < len(candidates) else int(np.argmax(scores[root]))
                value = energies[candidates[diagnostic]]
                target_note = ''
                if target is not None:
                    target_note = f" CIS overlap = {strengths[root, diagnostic]:.4f}  singles character = {character[root, diagnostic]:.4f}"
                    target_note += f"  {target[2][root]} singles weight = {irrep_weights[root, diagnostic]:.4f}"
                print(f" {label} Davidson tracking {iteration} root {root + 1}: "
                      f"overlap = {abs(overlap[root, diagnostic]):.4f}  E = {value.real:.8f}  Im = {value.imag:.3e}  "
                      f"{'matched' if matched[root] else 'held'}{target_note}", flush = True)

    # Hold unresolved roots by projecting the previous vector into the current basis.
    targets = np.empty((coefficients.shape[0], nroot), dtype = coefficients.real.dtype)
    for root, index in enumerate(selected):
        targets[:, root] = normalized[:, index].real if matched[root] else cross[root]
    extras = np.setdiff1d(real_indices, selected, assume_unique = False)
    if target is None:
        extras = extras[np.argsort(energies.real[extras])][:nroot]
    else:
        anchor_strength = strengths.max(axis = 0)
        extras = extras[np.argsort(-anchor_strength[np.searchsorted(candidates, extras)], kind = 'stable')][:nroot]
    directions = np.concatenate((targets, normalized[:, extras].real), axis = 1)
    lengths = np.linalg.norm(directions, axis = 0)
    if np.any(lengths[:nroot] <= np.finfo(directions.dtype).eps):
        raise RuntimeError(f"{label} Davidson subspace lost a tracked physical direction")
    valid = lengths > np.finfo(directions.dtype).eps
    return root_energies, directions[:, valid] / lengths[valid], matched, recovery

def eom_response_pairs(inp, state, guesses, energies, *, singlet, fit_indices = None):
    dtype = inp.dtype2
    device = inp.device
    nocc, nvir = state['nocc'], state['nvir']
    nov = nocc * nvir
    gaps = state['Dai'].reshape(nov).to(dtype)
    Cocc, Cvir = state['Cocc'].to(dtype), state['Cvir'].to(dtype)
    norb = Cocc.size(0)
    ri = state['mf'].with_df
    ri_block = max(1, min(inp.aux_block or 16, (128 << 20) // (8 * norb ** 2)))
    modes_per_root = min(8, nov)
    width, max_shifts = min(32, nov), 16
    check_width = min(8, nov)
    nprobe = width + check_width
    channels = 1 if singlet else 2

    if not guesses:
        guess = np.zeros(nov)
        index = int(gaps.argmax())
        guess[index] = 1.0
        guesses, energies = [guess], [-gaps[index].item()]

    def bare_response(r1):
        response_ao = Cvir @ r1
        for packed in ri.loop(blksize = ri_block):
            size = len(packed)
            # Apply r1 before forming the virtual RI leg.
            block = torch.as_tensor(lib.unpack_tril(packed), dtype = dtype, device = device).reshape(-1, norb)
            virtual = block @ response_ao
            occupied = block @ Cocc
            del block
            virtual = virtual.reshape(size, norb, nocc).transpose(1, 2).reshape(-1, norb) @ Cvir
            occupied = occupied.reshape(size, norb, nocc).transpose(1, 2).reshape(-1, norb)
            bare = (occupied @ Cvir).reshape(size, nocc, nvir).transpose(1, 2).reshape(size, nov)
            occupied = occupied @ Cocc
            occupied = occupied.reshape(size, nocc, nocc).transpose(1, 2).reshape(-1, nocc) @ r1.T
            virtual -= occupied
            del occupied
            bar = virtual.reshape(size, nocc, nvir).transpose(1, 2).reshape(size, nov)
            del virtual
            yield bare, bar
            del bare, bar

    def damped_columns(r1, omega):
        # Retain the damped column fit when the denominator approaches a pole.
        norms = torch.zeros((2, nov), dtype = dtype, device = device)
        for bare, bar in bare_response(r1):
            norms[0] += bare.square().sum(0)
            norms[1] += bar.square().sum(0)
            del bare, bar
        norms /= norms.amax(dim = 1, keepdim = True).clamp_min(torch.finfo(dtype).tiny)
        anchors = r1.reshape(nov).square()
        anchors /= anchors.max().clamp_min(torch.finfo(dtype).tiny)
        score = norms.sum(0) + anchors
        pivots = torch.argsort(score, descending = True, stable = True)[:modes_per_root]
        del norms, anchors, score

        rows = torch.zeros((modes_per_root, nov), dtype = dtype, device = device)
        split = modes_per_root - modes_per_root // 2
        nminus = modes_per_root - split if not singlet else 0
        if nminus:
            minus = torch.zeros((nminus, nov), dtype = dtype, device = device)
        for bare, bar in bare_response(r1):
            rows.addmm_(bar[:, pivots].T, bare)
            rows.addmm_(bare[:, pivots].T, bar)
            if nminus:
                minus.addmm_(bare[:, pivots[:nminus]].T, bar)
                minus.addmm_(bar[:, pivots[:nminus]].T, bare, alpha = -1.0)
            del bare, bar
        if nminus:
            rows[split:] = minus
            pivots[split:] = pivots[:nminus]
            del minus
        denominator = gaps[pivots, None] + gaps[None, :] + omega
        floor = torch.finfo(dtype).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
        rows /= denominator
        return rows

    def generator_action(r1, factors, vectors):
        result = torch.zeros((channels, nov, nprobe), dtype = dtype, device = device)
        tile = max(1, min(4, (32 << 20) // (nov * nprobe * vectors.element_size())))
        for bare, bar in bare_response(r1):
            for step in range(0, max_shifts, tile):
                weights = factors[step:step + tile].T.contiguous()
                weighted = (weights[:, :, None] * vectors[:, None, :]).reshape(nov, -1)
                direct = (bare.T @ (bar @ weighted)).reshape(nov, -1, nprobe)
                direct = torch.einsum('Ps, PsK->PK', weights, direct)
                reverse = (bar.T @ (bare @ weighted)).reshape(nov, -1, nprobe)
                reverse = torch.einsum('Ps, PsK->PK', weights, reverse)
                # The positive channel is antisymmetrized in the triplet solver.
                result[0] -= direct + reverse
                if not singlet:
                    result[1] -= direct - reverse
                del weighted, weights, direct, reverse
            del bare, bar
        return result

    candidate_roots = len(guesses) if inp.flag_davidson else min(inp.nroot, len(guesses))
    if fit_indices is None:
        fit_indices = range(candidate_roots)
    fit_roots = len(fit_indices)
    xo_modes, yv_modes, snapshots = [], [], []
    label = 'Singlet' if singlet else 'Triplet'
    probe_rng = torch.Generator(device = device).manual_seed(0)
    check_rng = torch.Generator(device = device).manual_seed(1)
    pair_budget = modes_per_root * min(nocc, nvir)
    for index in fit_indices:
        r1 = torch.as_tensor(guesses[index], dtype = dtype, device = device).reshape(nvir, nocc)
        omega = float(energies[index])
        # Factor the gap denominator with a bounded Cauchy expansion.
        positive_gaps = -gaps.double() - 0.5 * omega
        tolerance = torch.finfo(dtype).eps ** 0.5
        if positive_gaps.amin() > tolerance * positive_gaps.amax().clamp_min(0.5):
            product = torch.ones(nov, dtype = torch.float64, device = device)
            factors = torch.empty((max_shifts, nov), dtype = dtype, device = device)
            for step in range(max_shifts):
                index = product.abs().argmax().reshape(1)
                shift = positive_gaps.index_select(0, index)
                denom = positive_gaps + shift
                factors[step] = (2.0 * shift).sqrt() * product / denom
                product *= (positive_gaps - shift) / denom
            # The omitted relative term is product_p * product_q.
            fits_gap = product.abs().amax().square() <= tolerance
            del product, denom, shift
            if fits_gap:
                trial = torch.randn((nov, width), dtype = dtype, device = device, generator = probe_rng)
                check = torch.randn((nov, check_width), dtype = dtype, device = device, generator = check_rng)
                trial = torch.cat((trial, check), dim = 1)
                del check
                actions = generator_action(r1, factors, trial).transpose(1, 2).double()
                del trial
                norm = torch.linalg.vector_norm(actions[:, :width], dim = (1, 2), keepdim = True)
                actions[:, :width] /= norm.clamp_min(torch.finfo(torch.float64).tiny)
                actions = actions.reshape(channels, nprobe, nvir, nocc)
                snapshots.append(actions.cpu() if inp.cpu_offload and device.type == 'cuda' else actions)
                del norm, actions, r1, factors, positive_gaps
                continue
            del factors
        del positive_gaps
        modes = damped_columns(r1, omega)
        del r1
        left, singular, right = torch.linalg.svd(modes.reshape(modes_per_root, nvir, nocc).double(), full_matrices = False)
        keep = singular > max(inp.rcond_g, 10.0 * torch.finfo(dtype).eps) * singular.amax()
        xo_modes.append(right[keep])
        yv_modes.append(left.transpose(1, 2)[keep])
        del modes, left, singular, right, keep

    fitted_roots = len(snapshots)
    if snapshots:
        # Fit occupied and virtual bases jointly to the sampled generator range.
        occupied_density = torch.zeros((nocc, nocc), dtype = torch.float64, device = device)
        virtual_density = torch.zeros((nvir, nvir), dtype = torch.float64, device = device)
        for action in snapshots:
            action = action[:, :width].to(device)
            flat = action.reshape(-1, nocc)
            occupied_density.addmm_(flat.T, flat)
            del flat
            flat = action.transpose(-1, -2).reshape(-1, nvir)
            virtual_density.addmm_(flat.T, flat)
            del flat, action
        _, occupied = torch.linalg.eigh(occupied_density)
        _, virtual = torch.linalg.eigh(virtual_density)
        del occupied_density, virtual_density
        scores = torch.zeros((nvir, nocc), dtype = torch.float64, device = device)
        check_scores = []
        for action in snapshots:
            action = action.to(device)
            projected = (action.transpose(-1, -2) @ virtual).transpose(-1, -2) @ occupied
            projected.square_()
            scores += projected[:, :width].sum(dim = (0, 1))
            check_scores.append(projected[:, width:].sum(dim = 1).flatten(1))
            del projected, action
        del snapshots
        baseline_rank = min(nov, fitted_roots * pair_budget)
        rank_cap = min(nov, 2 * candidate_roots * pair_budget - sum(len(modes) for modes in xo_modes))
        values, indices = scores.flatten().topk(rank_cap)
        indices = indices[values > torch.finfo(dtype).eps * values[0]]
        if len(indices):
            # Check every root and channel on probes excluded from the fit.
            holdout_tol = inp.holdout_tol
            check = torch.stack(check_scores)
            total = check.sum(dim = -1, keepdim = True)
            missing = (total - check[..., indices].cumsum(dim = -1)).clamp_min_(0)
            missing /= total.clamp_min(torch.finfo(torch.float64).tiny)
            worst = missing.amax(dim = 0)
            required = int((worst.amax(dim = 0) > holdout_tol ** 2).sum().item()) + 1
            rank = min(len(indices), max(baseline_rank, required))
            residuals = ", ".join(f"{value:.3f}" for value in worst[:, rank - 1].sqrt().tolist())
            print(f" {label} RI response rank: {rank}/{len(indices)}, held-out residual [{residuals}] (target {holdout_tol:.2f})", flush = True)
            indices = indices[:rank]
            del check, total, missing, worst
        xo_modes.append(occupied[:, indices % nocc].T)
        yv_modes.append(virtual[:, indices // nocc].T)
        del scores, check_scores, values, indices, occupied, virtual

    xo = torch.cat(xo_modes)
    yv = torch.cat(yv_modes)
    del xo_modes, yv_modes
    orthonormal = len(xo) and fitted_roots == fit_roots and inp.rcond_g <= 1.0
    if not len(xo):
        # A symmetry-forbidden singles-to-doubles coupling can give zero columns.
        singles = torch.stack([torch.as_tensor(guesses[index], dtype = torch.float64, device = device) for index in fit_indices])
        left, singular, right = torch.linalg.svd(singles.reshape(-1, nvir, nocc), full_matrices = False)
        keep = singular > max(inp.rcond_g, 10.0 * torch.finfo(dtype).eps) * singular.amax()
        xo, yv = right[keep], left.transpose(1, 2)[keep]
        del singles, left, singular, right, keep
        print(f" {label} CIS doubles response is zero; using separable CIS directions", flush = True)
    if orthonormal:
        # Distinct products of the same two orthonormal bases have unit overlap.
        gram = transform = torch.eye(len(xo), dtype = dtype, device = device)
    else:
        gram = (xo @ xo.T) * (yv @ yv.T)
        eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (gram + gram.T))
        keep = eigenvalues >= inp.rcond_g
        if not torch.any(keep):
            raise RuntimeError("Singlet doubles response has no usable overlap modes")
        transform = eigenvectors[:, keep] * eigenvalues[keep].rsqrt()[None, :]
    print(f" {label} CIS doubles response (RI): roots {[index + 1 for index in fit_indices]} of {candidate_roots} CIS candidates, "
          f"{fitted_roots} matrix-free, {width} operator probes per root, "
          f"{len(xo)} product factors, pair rank {transform.shape[1]}", flush = True)
    return xo.to(dtype), yv.to(dtype), transform.to(dtype), gram.to(dtype)


def solve_eom_states(inp, out, state, *, singlet):
    label, spin = ('singlet', 's') if singlet else ('triplet', 't')
    solver = solve_singlet_excited_states if singlet else solve_triplet_excited_states
    guesses, energies, target, indices = eom_cis_guesses(inp, state, singlet)
    nroot = inp.nroot
    if not 1 <= nroot <= len(guesses):
        raise ValueError(f'{label.capitalize()} Davidson needs {nroot} CIS guesses; found {len(guesses)}')
    pool = np.asarray(guesses)
    power = np.abs(pool) ** 2
    norms = power.sum(axis = 1)
    if target is None:
        mf = state['mf']
        mol = mf.mol
        masks = np.ones((len(pool), pool.shape[1]), dtype = bool)
        labels = [f'CIS {i + 1}' for i in range(len(pool))]
        if mol.symmetry:
            orbitals = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff)
            start = state['ncore']
            stop = start + state['nocc']
            pairs = symm.direct_prod(orbitals[stop:], orbitals[start:stop], groupname = mol.groupname).reshape(-1)
            irreps = np.asarray(mol.irrep_id)[:, None] == pairs
            weights = power @ irreps.T
            for index, irrep in enumerate(weights.argmax(axis = 1)):
                if weights[index, irrep] >= 0.5 * norms[index]:
                    masks[index] = irreps[irrep]
                    labels[index] += f' ({mol.irrep_name[irrep]})'
        indices = range(nroot)
    else:
        references, masks, labels = target

    previous, results = [], []
    single_input = replace(inp, nroot = 1)
    for slot, index in enumerate(indices):
        mask = masks[index if target is None else slot]
        anchor = pool[index] / np.sqrt(norms[index]) if target is None else references[slot]
        name = labels[index if target is None else slot]
        starts = [guess for guess, norm, weight in zip(guesses, norms, power[:, mask].sum(axis = 1)) if weight >= 0.5 * norm]
        print(f'\n {label.capitalize()} state {slot + 1}: {name}', flush = True)
        root_state = state.copy()
        root_state['eom_root'] = (guesses, energies, (anchor[None, :], mask[None, :], [name]), [index], starts, previous)
        start_time = time.time()
        result = solver(single_input, out, root_state)
        energy, r1, core, xo, yv = (getattr(result, key + spin) for key in ('e_exc_', 'r1_', 'R_KL_', 'xo_', 'yv_'))
        converged = root_state.pop('eom_converged')
        if converged:
            previous.append((r1[0], core[0], xo, yv))
        results.append((energy, r1, core, xo, yv, converged))
        print(f'\n {label.capitalize()} state {slot + 1}: {energy[0].item():.8f} Eh, n_amp = {len(xo)}, time = {time.time() - start_time:.6f} s, converged = {converged}', flush = True)
        del root_state, result
    if target is None:
        results.sort(key = lambda item: (not item[-1], item[0].item()))
    if not all(item[-1] for item in results):
        warnings.warn(f'Some {label} candidates did not converge; the lowest roots are unverified.', RuntimeWarning)
    energies, r1, cores, xo, yv, converged = zip(*results)
    if nroot == 1:
        cores, xo, yv = cores[0], xo[0], yv[0]
    else:
        # Keep one pair basis per root, padded only in the returned tensors.
        rank = max(len(x) for x in xo)
        cores = torch.cat([torch.nn.functional.pad(c, (0, rank - c.size(-1), 0, rank - c.size(-1))) for c in cores])
        xo = torch.stack([torch.nn.functional.pad(x, (0, 0, 0, rank - len(x))) for x in xo])
        yv = torch.stack([torch.nn.functional.pad(y, (0, 0, 0, rank - len(y))) for y in yv])
    print()
    for root, (energy, status) in enumerate(zip(energies, converged), 1):
        print(f' {label.capitalize()} result {root}: {energy[0].item():.8f} Eh, converged = {status}', flush = True)
    state['eom_converged_' + spin] = all(converged)
    return replace(out, **{'e_exc_' + spin: torch.cat(energies), 'r1_' + spin: torch.cat(r1),
                           'R_KL_' + spin: cores, 'xo_' + spin: xo, 'yv_' + spin: yv})


def eom_deflation(previous, xo, yv, transform, inp, *, physical_projection = None):
    vectors = []
    for r1, core, old_xo, old_yv in previous:
        old_xo, old_yv = old_xo.to(xo), old_yv.to(yv)
        if physical_projection is None:
            overlap = transform.T @ ((xo @ old_xo.T) * (yv @ old_yv.T))
            projected = (overlap @ core.to(xo) @ overlap.T).reshape(-1)
            del overlap
        else:
            rp, rm = core.to(xo)
            positive, negative = physical_projection(rp, rm, old_xo, old_yv)
            projected = torch.cat(((transform.T @ positive @ transform).reshape(-1),
                                   (transform.T @ negative @ transform).reshape(-1)))
            del rp, rm, positive, negative
        vectors.append(torch.cat((r1.reshape(-1), projected.cpu())))
        del old_xo, old_yv, projected
    if not vectors:
        return None
    # These are covectors of the physical overlap in the new coordinates.
    cross = torch.stack(vectors)
    del vectors
    values, modes = torch.linalg.eigh((cross @ cross.T).double())
    keep = values > max(inp.rcond_g, 100.0 * torch.finfo(xo.dtype).eps) * values.max().clamp_min(1.0)
    if not torch.any(keep):
        return None
    excluded = (modes[:, keep] / values[keep].sqrt()).T.to(cross) @ cross
    print(f' Cross-basis deflation: {len(excluded)} of {len(previous)} previous states', flush = True)
    return excluded


def solve_singlet_excited_states(inp, out, state):
    root_data = state.pop('eom_root', None)
    if inp.flag_davidson and root_data is None:
        return solve_eom_states(inp, out, state, singlet = True)
    dtype = inp.dtype
    dtype2 = inp.dtype2
    np_dtype = torch.empty((), dtype = dtype2).numpy().dtype
    device = inp.device

    # Unpack the workspace
    nocc = state['nocc']
    nvir = state['nvir']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    ntheta = state['ntheta']
    seed_3 = state['seed_3']
    po = state['po']
    hv = state['hv']
    M_KL = state['M_KL']
    xo_g, yv_g, T_KL = state['xo'], state['yv'], state['T_KL']

    if root_data is None:
        cis_guesses, cis_energies, target, fit_indices = eom_cis_guesses(inp, state, singlet = True)
        starts, previous = cis_guesses, ()
    else:
        cis_guesses, cis_energies, target, fit_indices, starts, previous = root_data
    xo, yv, core_to_amp, WW_amp = eom_response_pairs(inp, state, cis_guesses, cis_energies, singlet = True, fit_indices = fit_indices)
    n_amp, n_response = core_to_amp.shape
    excluded = eom_deflation(previous, xo, yv, core_to_amp, inp)

    Foo_hat = state['Foo_hat'].to(dtype2)
    Fov_hat = state['Fov_hat'].to(dtype2)
    Fvv_hat = state['Fvv_hat'].to(dtype2)
    Foo_hat_add = state['Foo_hat_add'].to(dtype2)
    Fvv_hat_add = state['Fvv_hat_add'].to(dtype2)
    Roo_ph_a = state['Roo_ph_a']
    Rov_ph_a = state['Rov_ph_a']
    Rvo_ph_a = state['Rvo_ph_a']
    Rvv_ph_a = state['Rvv_ph_a']
    Rvo_TKL_minus_a = state['Rvo_TKL_minus_a']
    Rvo_TKL_plus_a = state['Rvo_TKL_plus_a']
    xchunk = max(1, int(state['xchunk'] * (state['n_amp'] / max(state['n_amp'], n_amp)) ** 2))
    sylvester_gaps, rotation = sylvester_spectrum(xo, yv, eo, ev, core_to_amp)
    sylvester_gaps, rotation = sylvester_gaps.to(dtype2), rotation.to(dtype2)

    state.clear()

    nov = nvir * nocc
    n_dim = nov + n_response * n_response
    phi_amp = xo[:, :, None] * yv[:, None, :]
    phi_g = xo_g[:, :, None] * yv_g[:, None, :]
    O_amp, V_amp = xo @ xo.T, yv @ yv.T
    W_amp = O_amp * V_amp
    O_g, V_g = xo @ xo_g.T, yv @ yv_g.T
    W_g = O_g * V_g
    WT2 = W_g @ T_KL
    X = xo @ po.T
    Y = yv @ hv.T
    M_XY = M_KL @ (X * Y).T

    # Sample in the orthonormal response space to avoid amplifying weak product modes.
    rng_r = torch.Generator(device = device)
    rng_r.manual_seed(seed_3)
    probes = ntheta_empty((ntheta, n_response), dtype2, device, True)
    R0_ph = ntheta_empty((ntheta, nvir, nocc), dtype2, device, inp.cpu_offload)
    for s in range(0, ntheta, xchunk):
        e = min(s + xchunk, ntheta)
        eta = 2.0 * torch.randint(0, 2, (e - s, n_response), generator = rng_r, dtype = dtype2, device = device) - 1.0
        probes[s:e] = eta
        R0_ph[s:e] = torch.einsum('xK, Kia->xai', eta @ core_to_amp.T, phi_amp)
        del eta
    del rng_r

    def vector_to_amplitudes(vector):
        r1 = torch.as_tensor(vector[:nov].copy(), dtype = dtype2, device = device).reshape(nvir, nocc)
        R_KL = torch.as_tensor(vector[nov:].copy(), dtype = dtype2, device = device).reshape(n_response, n_response)
        R_to_amp = (0.5 * (R_KL + R_KL.T)) @ core_to_amp.T
        R_KL = core_to_amp @ R_to_amp
        return r1, 0.5 * (R_KL + R_KL.T), R_to_amp

    def amplitudes_to_vector(r1, R_KL):
        R_KL = core_to_amp.T @ R_KL @ core_to_amp
        return torch.cat((r1.reshape(-1), R_KL.reshape(-1))).detach().cpu().numpy()

    def compute_F_bar(r1):
        Foo_bar = Fov_hat @ r1
        Fvo_bar = Fvv_hat @ r1 - r1 @ Foo_hat
        Fvv_bar = - r1 @ Fov_hat
        for _, _, Roo, Rov, Rvo, Rvv in Prefetch((Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a), ntheta, xchunk):
            Roo, Rov, Rvo, Rvv = [q.to(dtype2) for q in (Roo, Rov, Rvo, Rvv)]
            q = torch.einsum('xia, ai->x', Rov, r1)
            tmp_o = Rov @ r1
            tmp_v = Rvv @ r1
            Foo_bar += (2.0 * q[:, None, None] * Roo - tmp_o @ Roo).sum(0) / ntheta
            Fvo_bar += (2.0 * q[:, None, None] * Rvo - tmp_v @ Roo).sum(0) / ntheta
            Fvv_bar += (2.0 * q[:, None, None] * Rvv - tmp_v @ Rov).sum(0) / ntheta
            del Roo, Rov, Rvo, Rvv, q, tmp_o, tmp_v
        tmp = hv @ r1 @ po.T
        Fov_bar = 2.0 * po.T @ ((M_KL @ tmp.diag())[:, None] * hv) - po.T @ ((M_KL * tmp) @ hv)
        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def compute_F_add(core):
        tmp = M_XY @ core
        Foo_add = 2.0 * po.T @ ((Y.T * tmp) @ xo)
        Fvv_add = - 2.0 * yv.T @ (tmp * X.T).T @ hv
        del tmp
        for _, _, Rov in Prefetch((Rov_ph_a,), ntheta, xchunk):
            Rov = Rov.to(dtype2)
            tmp = yv @ Rov.transpose(1, 2) @ xo.T
            tmp = xo.T @ (tmp * core) @ yv
            Foo_add -= (Rov @ tmp.transpose(1, 2)).sum(0) / ntheta
            Fvv_add += (tmp.transpose(1, 2) @ Rov).sum(0) / ntheta
            del Rov, tmp
        return Foo_add, Fvv_add

    def contract_doubles(core, xo_core, yv_core, phi_core, probe):
        tmp = xo_core @ probe
        diagonal = torch.einsum('xKa, Ka->xK', tmp, yv_core)
        direct = torch.einsum('xK, Kia->xai', diagonal @ core.T, phi_core)
        cross = tmp @ yv_core.T
        return 2.0 * direct - yv_core.T @ (cross * core.T) @ xo_core

    def update_r1(r1, R_KL, Fov_bar, Fvo_bar):
        rho1 = Fvo_bar.clone()
        rho1 += contract_doubles(T_KL, xo_g, yv_g, phi_g, Fov_bar[None])[0]
        rho1 += contract_doubles(R_KL, xo, yv, phi_amp, Fov_hat[None])[0]

        # G/H: Use each core's occupied and virtual factors.
        for _, _, Roo, Rov, Rvv in Prefetch((Roo_ph_a, Rov_ph_a, Rvv_ph_a), ntheta, xchunk):
            Roo, Rov, Rvv = Roo.to(dtype2), Rov.to(dtype2), Rvv.to(dtype2)
            Roo_bar = Rov @ r1
            Rvv_bar = - r1 @ Rov
            T_A = contract_doubles(T_KL, xo_g, yv_g, phi_g, Rov)
            R_A = contract_doubles(R_KL, xo, yv, phi_amp, Rov)
            rho1 += ((Rvv_bar @ T_A).sum(0) + (Rvv @ R_A).sum(0)) / ntheta
            rho1 -= ((T_A @ Roo_bar).sum(0) + (R_A @ Roo).sum(0)) / ntheta
            del T_A, R_A, Roo, Rov, Rvv, Roo_bar, Rvv_bar

        return rho1

    def linear_doubles_core(core, xo_core, yv_core, phi_core, O, V, WC, Roo, Rov, Rvv, p, Roo_bar = None, Rvv_bar = None):
        oo = xo @ Roo.transpose(1, 2) @ xo_core.T
        vv = yv @ Rvv @ yv_core.T
        Ao, Av = oo * V, vv * O
        Ao_core, Av_core = Ao @ core, Av @ core
        if Roo_bar is None:
            dA = (Ao_core @ Ao.transpose(1, 2)).sum(0)
            dB = (Av_core @ Av.transpose(1, 2)).sum(0)
            dC = - (Av_core @ Ao.transpose(1, 2)).sum(0)
            joint = (oo * vv).sum(0)
        else:
            oo_bar = xo @ Roo_bar.transpose(1, 2) @ xo_core.T
            vv_bar = yv @ Rvv_bar @ yv_core.T
            Aob, Avb = oo_bar * V, vv_bar * O
            Aob_core, Avb_core = Aob @ core, Avb @ core
            dA = (Aob_core @ Ao.transpose(1, 2) + Ao_core @ Aob.transpose(1, 2)).sum(0)
            dB = (Avb_core @ Av.transpose(1, 2) + Av_core @ Avb.transpose(1, 2)).sum(0)
            dC = - (Avb_core @ Ao.transpose(1, 2) + Av_core @ Aob.transpose(1, 2)).sum(0)
            joint = (oo_bar * vv + oo * vv_bar).sum(0)
            del oo_bar, vv_bar, Aob, Avb, Aob_core, Avb_core
        del oo, vv, Ao, Av, Ao_core, Av_core

        direct = torch.einsum('xia, Kia->xK', Rov, phi_core)
        cross = yv_core @ Rov.transpose(1, 2) @ xo_core.T
        exchange = ((O @ (core * cross)) * V).sum(2)
        feedback = 2.0 * (direct @ WC.T) - exchange
        dD = p.T @ feedback - joint @ WC.T
        return dA, dB, dC, dD, feedback

    def update_r2_body(r1, R_KL, Roo, Rov, Rvo, Rvv, WR2):
        Roo_bar = Rov @ r1
        Rvo_bar = Rvv @ r1 - r1 @ Roo
        Rvv_bar = - r1 @ Rov
        p = torch.einsum('xKi, Ki->xK', yv @ Rvo, xo)
        p_bar = torch.einsum('xKi, Ki->xK', yv @ Rvo_bar, xo)
        del Rvo_bar

        tA, tB, tC, tD, T_feedback = linear_doubles_core(T_KL, xo_g, yv_g, phi_g, O_g, V_g, WT2, Roo, Rov, Rvv, p_bar, Roo_bar, Rvv_bar)
        del Roo_bar, Rvv_bar
        rA, rB, rC, rD, R_feedback = linear_doubles_core(R_KL, xo, yv, phi_amp, O_amp, V_amp, WR2, Roo, Rov, Rvv, p)
        dD = tD + rD + T_feedback.T @ R_feedback
        dF = p_bar.T @ p
        return tA + rA, tB + rB, tC + rC, dD, dF

    def quadratic_body(core, Rov, U, V, xo_core, yv_core, phi_core, O, V_overlap, W):
        # Symmetric sample pair (U_ai V_bj + V_ai U_bj)/2; O(ns*N**3).
        core_S = core @ W.T
        oo_U = xo @ (Rov @ U).transpose(1, 2) @ xo_core.T
        oo_V = xo @ (Rov @ V).transpose(1, 2) @ xo_core.T
        vv_U = yv @ (U @ Rov) @ yv_core.T
        vv_V = yv @ (V @ Rov) @ yv_core.T
        ou = V_overlap * oo_U
        ov = V_overlap * oo_V
        vu = O * vv_U
        vv = O * vv_V

        # A and the combined C/D occupied exchanges.
        rho_A = 0.5 * (ou @ core @ ov.transpose(1, 2) + ov @ core @ ou.transpose(1, 2)).sum(0)
        rho_CD = 0.25 * (vu @ core @ ov.transpose(1, 2) + vv @ core @ ou.transpose(1, 2)).sum(0)
        rho_CD += 0.25 * (oo_U * vv_V + oo_V * vv_U).sum(0) @ core_S
        del oo_U, oo_V, vv_U, vv_V, ou, ov, vu, vv

        p_U = torch.einsum('xKi, Ki->xK', yv @ U, xo)
        p_V = torch.einsum('xKi, Ki->xK', yv @ V, xo)
        # Spin-adapted exchange action, with the core kept deterministic.
        def exchange(Rov):
            tmp = yv_core @ Rov.transpose(1, 2) @ xo_core.T
            tmp = xo_core.T @ (tmp * core) @ yv_core
            return torch.einsum('xKi, Ki->xK', yv @ tmp.transpose(1, 2), xo)

        QUQ = Rov @ U @ Rov
        QVQ = Rov @ V @ Rov
        p_QUQ = torch.einsum('xia, Kia->xK', QUQ, phi_core)
        p_QVQ = torch.einsum('xia, Kia->xK', QVQ, phi_core)
        rho_CD -= 0.5 * (p_U.T @ p_QVQ + p_V.T @ p_QUQ) @ core_S
        rho_CD += 0.25 * (p_U.T @ exchange(QVQ) + p_V.T @ exchange(QUQ))
        del QUQ, QVQ, p_QUQ, p_QVQ, p_U, p_V, core_S
        return rho_A + rho_CD + rho_CD.T

    compiled_r2 = {}
    do_compile_r2 = inp.use_compile and device.type == 'cuda' and n_amp >= inp.compile_min_ninterp

    def run_r2_chunk(name, body, *args):
        if not do_compile_r2:
            return body(*args)
        if name not in compiled_r2:
            try:
                compiled_r2[name] = torch.compile(body)
            except Exception as e:
                print(" update_r2 (%s): torch.compile unavailable (%s), keeping eager" % (name, e), flush = True)
                compiled_r2[name] = body
        fn = compiled_r2[name]
        if fn is body:
            return body(*args)
        try:
            return fn(*args)
        except Exception as e:
            print(" update_r2 (%s): compiled execution failed (%s), keeping eager" % (name, e), flush = True)
            compiled_r2[name] = body
        return body(*args)

    def update_r2(r1, R_KL, R_to_amp, Foo_bar, Fvv_bar):
        WR2 = W_amp @ R_KL

        rho2 = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho2_CDE = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        buffers = (Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a, probes, R0_ph)
        for _, _, Roo, Rov, Rvo, Rvv, Tm, Tp, eta, U0 in Prefetch(buffers, ntheta, xchunk):
            Roo, Rov, Rvo, Rvv, Tm, Tp = [q.to(dtype2) for q in (Roo, Rov, Rvo, Rvv, Tm, Tp)]
            dA, dB, dC, dD, dF = run_r2_chunk('linear', update_r2_body, r1, R_KL, Roo, Rov, Rvo, Rvv, WR2)
            rho2 += (dA + dB + dF + dF.T) / ntheta
            rho2_CDE += (dC + dD) / ntheta

            # seed_1 integral stream paired with independent seed_2 T2 samples.
            rho2 += (run_r2_chunk('quadratic', quadratic_body, R_KL, Rov, Tp, Tp, xo, yv, phi_amp, O_amp, V_amp, W_amp) - run_r2_chunk('quadratic', quadratic_body, R_KL, Rov, Tm, Tm, xo, yv, phi_amp, O_amp, V_amp, W_amp)) / ntheta

            # Seed_3 probes represent the symmetric R2 core in orthonormal coordinates.
            V0 = torch.einsum('xK, Kia->xai', eta @ R_to_amp, phi_amp)
            rho2 += run_r2_chunk('quadratic', quadratic_body, T_KL, Rov, U0, V0, xo_g, yv_g, phi_g, O_g, V_g, W_g) / ntheta
            del Roo, Rov, Rvo, Rvv, Tm, Tp, eta, U0, V0, dA, dB, dC, dD, dF

        # E uses cross overlaps for the ground-state core.
        tmp_v = O_amp * (yv @ (Fvv_hat + Fvv_hat_add) @ yv.T)
        tmp_o = V_amp * (xo @ (Foo_hat + Foo_hat_add).T @ xo.T)
        tmp_v_bar = O_g * (yv @ Fvv_bar @ yv_g.T)
        tmp_o_bar = V_g * (xo @ Foo_bar.T @ xo_g.T)
        rho2_CDE += WR2 @ (tmp_v - tmp_o).T + WT2 @ (tmp_v_bar - tmp_o_bar).T
        rho2 += rho2_CDE + rho2_CDE.T
        rho2 = 0.5 * (rho2 + rho2.T)
        return 0.5 * (rho2 + rho2.T)

    def matvec(vector):
        r1, R_KL, R_to_amp = vector_to_amplitudes(vector)
        Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar(r1)
        rho1 = update_r1(r1, R_KL, Fov_bar, Fvo_bar)
        Foo_bar_add, Fvv_bar_add = compute_F_add(R_KL)
        rho2 = update_r2(r1, R_KL, R_to_amp, Foo_bar + Foo_bar_add, Fvv_bar + Fvv_bar_add)
        vector = amplitudes_to_vector(rho1, rho2)
        del r1, R_KL, R_to_amp, rho1, rho2, Foo_bar, Fov_bar, Fvo_bar, Fvv_bar, Foo_bar_add, Fvv_bar_add
        if excluded is not None:
            rows = excluded.numpy()
            vector -= rows.T @ (rows @ vector)
        return vector

    # Diagonal of the projected orbital-energy action in symmetric core coordinates.
    nroot = min(inp.nroot, nov + n_response * (n_response + 1) // 2)
    if target is not None and len(target[0]) != nroot:
        raise ValueError('The Singlet space has fewer independent roots than requested targets')
    left = (rotation * sylvester_gaps[None, :]) @ rotation.T
    right = core_to_amp.T @ WW_amp @ core_to_amp
    dcore = left.diag()[:, None] * right.diag()[None, :] + right.diag()[:, None] * left.diag()[None, :]
    dcore = 0.5 * (dcore + left * right + (left * right).T)
    dcore = 0.5 * (dcore + dcore.T)
    diagonal = torch.cat(((-Dai).reshape(-1), dcore.reshape(-1))).detach().cpu().numpy()
    del left, right, dcore

    def precondition(residual, omega):
        r1 = torch.as_tensor(residual[:nov].copy(), dtype = dtype2, device = device).reshape(nvir, nocc)
        R_KL = torch.as_tensor(residual[nov:].copy(), dtype = dtype2, device = device).reshape(n_response, n_response)
        dR_KL = solve_sylvester(0.5 * (R_KL + R_KL.T), sylvester_gaps, omega, rotation)
        denominator = Dai + omega
        floor = torch.finfo(dtype2).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
        return torch.cat(((r1 / denominator).reshape(-1), dR_KL.reshape(-1))).detach().cpu().numpy()

    guesses = []
    for column in starts:
        vector = np.zeros(n_dim, dtype = np_dtype)
        vector[:nov] = column
        guesses.append(vector / np.linalg.norm(vector))

    if not inp.flag_davidson:
        guesses = mix_cis_guesses(guesses, nroot)
    for index in np.argsort(diagonal):
        if len(guesses) >= nroot:
            break
        vector = np.zeros(n_dim, dtype = diagonal.dtype)
        vector[index] = 1.0
        if index >= nov:
            R_KL = vector[nov:].reshape(n_response, n_response)
            R_KL[:] = 0.5 * (R_KL + R_KL.T)
        for _ in range(2):
            for guess in guesses:
                vector -= np.dot(guess, vector) * guess
        norm = np.linalg.norm(vector)
        if norm > 1.0e-10:
            guesses.append(vector / norm)

    # ---- excitation-energy iterations ----
    t_ = time.time()

    maxiter = inp.maxiter
    e_convergence = inp.e_convergence
    r_convergence = inp.r_convergence

    # The retained coordinates are orthonormal in the physical pair space.
    def metric_norm(vector):
        return torch.linalg.vector_norm(vector)

    def metric_dot(vector, other):
        return np.dot(vector, other)

    if inp.flag_davidson:
        print("\n starting THC-sRI-CCSD singlet Davidson solver", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += f" {'max_dE':^11}   {'ave_res':^10}"
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        max_space = max(40, 20 * nroot)
        lindep = max(10.0 * torch.finfo(dtype2).eps, 1.0e-12)
        basis = []
        sigma_basis = []

        def orthogonalize(vector, basis_vectors):
            if excluded is not None:
                vector -= excluded.T @ (excluded @ vector)
            norm = metric_norm(vector)
            if not torch.isfinite(norm) or norm < lindep:
                return None
            vector = vector / norm

            # Two passes keep the trial space orthogonal near convergence.
            for _ in range(2):
                for previous in basis_vectors:
                    vector -= torch.dot(previous, vector) * previous
            norm = metric_norm(vector)
            if not torch.isfinite(norm) or norm < lindep:
                return None
            return vector / norm

        for guess in guesses:
            vector = orthogonalize(torch.as_tensor(guess, dtype = dtype2).clone(), basis)
            if vector is not None:
                basis.append(vector)
                sigma_basis.append(torch.as_tensor(matvec(vector.numpy()), dtype = dtype2))
        if len(basis) < nroot:
            raise RuntimeError("Davidson initial vectors are linearly dependent")

        previous_e_exc = None
        previous_matched = np.zeros(nroot, dtype = bool)
        for davidson_i in range(1, maxiter + 1):
            V = torch.stack(basis, dim = 1)
            AV = torch.stack(sigma_basis, dim = 1)
            h_sub = V.T @ AV
            g_sub = V.T @ V
            g_sub = 0.5 * (g_sub + g_sub.T)
            overlap_values, overlap_vectors = torch.linalg.eigh(g_sub)
            overlap_cutoff = max(inp.rcond_g, 100.0 * torch.finfo(dtype2).eps) * torch.max(torch.abs(overlap_values))
            if overlap_values[0] < -overlap_cutoff:
                raise RuntimeError("Davidson subspace overlap has negative eigenvalues")
            retained = overlap_values > overlap_cutoff
            if torch.count_nonzero(retained) < nroot:
                raise RuntimeError("Davidson subspace has too few independent physical directions")
            transform = overlap_vectors[:, retained] / torch.sqrt(overlap_values[retained])[None, :]
            eigenvalues, coefficients = torch.linalg.eig(transform.T @ h_sub @ transform)
            cross = None if previous_e_exc is None else (np.stack(vectors) @ V.numpy()) @ transform.numpy()
            singles_basis = None if target is None else (V[:nov] @ transform).numpy()
            e_exc, selected, matched, recovery = davidson_root_selection(
                eigenvalues.numpy(), coefficients.numpy(), nroot, previous_e_exc, cross,
                debug = inp.m_debug, label = "Singlet", iteration = davidson_i, target = target, singles_basis = singles_basis)
            ritz_weights = transform @ torch.as_tensor(selected, dtype = dtype2)
            ritz_vectors = V @ ritz_weights
            ritz_sigma = AV @ ritz_weights
            omega = torch.as_tensor(e_exc, dtype = dtype2)
            max_dE = np.inf if previous_e_exc is None else np.abs(e_exc - previous_e_exc).max()
            energy_converged = np.all(matched & previous_matched) and max_dE < e_convergence
            residual = ritz_sigma[:, :nroot] - ritz_vectors[:, :nroot] * omega
            residual_norm = torch.stack([metric_norm(vector) for vector in residual.T])

            refresh_sigma = False
            cached_converged = residual_norm < r_convergence
            if torch.any(cached_converged) or energy_converged or davidson_i == maxiter:
                for root in range(nroot):
                    sigma = torch.as_tensor(matvec(ritz_vectors[:, root].numpy()), dtype = dtype2)
                    residual[:, root] = sigma - omega[root] * ritz_vectors[:, root]
                    residual_norm[root] = metric_norm(residual[:, root])
                    ritz_sigma[:, root] = sigma
                    del sigma
                refresh_sigma = torch.any(cached_converged & (residual_norm >= r_convergence)).item()
            converged = matched & ((residual_norm < r_convergence).numpy() | energy_converged)
            vectors = [ritz_vectors[:, root].numpy().copy() for root in range(nroot)]
            print(f"{davidson_i:4d}", end = "")
            for energy in e_exc:
                print(f"  {energy:11.8f}", end = "")
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                print(f"  {max_dE:11.4e}", end = "")
            previous_e_exc = e_exc.copy()
            previous_matched = matched
            print(f"   {residual_norm.mean().item():10.4e}", flush = True)
            if np.all(converged) or davidson_i == maxiter:
                break

            corrections = []
            for root in range(nroot):
                if converged[root]:
                    continue
                correction = torch.as_tensor(precondition(residual[:, root].numpy(), omega[root].item()), dtype = dtype2)
                vector = orthogonalize(correction, basis + corrections)
                if vector is not None:
                    corrections.append(vector)
                del correction
            for mode, value in recovery:
                weight = transform.numpy() @ mode
                shift = value * weight
                for right, left in ((weight.real, shift.real), (weight.imag, shift.imag)):
                    outside = AV.numpy() @ right - V.numpy() @ left
                    step = precondition(outside, value.real)
                    vector = orthogonalize(torch.as_tensor(step, dtype = dtype2), basis + corrections)
                    if vector is not None:
                        corrections.append(vector)
            if not corrections:
                warnings.warn("Davidson subspace cannot be expanded further.", RuntimeWarning)
                break
            if refresh_sigma or len(basis) + len(corrections) > max_space:
                basis, sigma_basis = [], []
                for root in range(ritz_vectors.shape[1]):
                    vector = ritz_vectors[:, root].clone()
                    sigma = ritz_sigma[:, root].clone()

                    # Apply every basis transformation to its cached sigma partner.
                    for _ in range(2):
                        for previous, previous_sigma in zip(basis, sigma_basis):
                            coefficient = torch.dot(previous, vector)
                            vector -= coefficient * previous
                            sigma -= coefficient * previous_sigma
                    norm = metric_norm(vector)
                    if torch.isfinite(norm) and norm >= lindep:
                        basis.append(vector / norm)
                        sigma_basis.append(torch.as_tensor(matvec(basis[-1].numpy()), dtype = dtype2) if refresh_sigma else sigma / norm)
                    del vector, sigma, norm
                restart_corrections = corrections
                corrections = []
                for correction in restart_corrections:
                    vector = orthogonalize(correction.clone(), basis + corrections)
                    if vector is not None:
                        corrections.append(vector)
                del restart_corrections
            for vector in corrections:
                basis.append(vector)
                sigma_basis.append(torch.as_tensor(matvec(vector.numpy()), dtype = dtype2))
            del V, AV, h_sub, g_sub, overlap_values, overlap_vectors, retained, transform
            del eigenvalues, coefficients, cross, selected, ritz_weights, ritz_vectors, ritz_sigma, residual, corrections
        if target is None:
            order = np.argsort(e_exc)
            e_exc, converged = e_exc[order], converged[order]
            vectors = [vectors[root] for root in order]
        print(separator, flush = True)
        if np.all(converged):
            print(" THC-sRI-CCSD Davidson solver converged in", davidson_i, "iterations!", flush = True)
        else:
            print(" THC-sRI-CCSD Davidson solver did not converge after", davidson_i, "iterations!", flush = True)

    else:
        flag_diis = inp.flag_diis
        diis_max_count = inp.diis_max_count
        diis_factor = inp.diis_factor
        diis_device = torch.device('cpu')

        # ---- fixed-point iterations with DIIS ----
        vectors = [guess.astype(np_dtype, copy = False) / metric_norm(torch.as_tensor(guess)).item() for guess in guesses]
        e_exc = torch.empty(nroot, dtype = dtype2).numpy()
        dr_tot = torch.empty(nroot, dtype = dtype2).numpy()
        residual_tot = torch.empty(nroot, dtype = dtype2).numpy()
        converged = np.zeros(nroot, dtype = bool)
        r_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        e_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        print("\n starting THC-sRI-CCSD singlet right-hand excitation iterations", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "   max_dE       max_dr      max_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        previous_e_exc = None
        for i in range(1, maxiter + 1):
            updated = vectors.copy()
            use_diis = flag_diis and 4 <= i <= maxiter
            if use_diis and i == 4:
                print("  start DIIS", flush = True)
            for root in range(nroot):
                if converged[root]:
                    continue
                vector = vectors[root]
                sigma = matvec(vector)
                energy = metric_dot(vector, sigma) / metric_dot(vector, vector)
                error = sigma - energy * vector
                residual = metric_norm(torch.as_tensor(error)).item()
                correction = precondition(error, energy)
                correction -= vector * metric_dot(vector, correction) / metric_dot(vector, vector)
                dr = metric_norm(torch.as_tensor(correction)).item()
                e_exc[root] = energy
                dr_tot[root] = dr
                residual_tot[root] = residual
                converged[root] = residual < r_convergence
                if not converged[root]:
                    trial = vector + correction
                    if use_diis:
                        r_add = torch.as_tensor(trial, dtype = dtype, device = diis_device)
                        e_add = torch.as_tensor(correction, dtype = dtype, device = diis_device)
                        r_all[root] = torch.cat([r_all[root], r_add.unsqueeze(0)], dim = 0)
                        e_all[root] = torch.cat([e_all[root], e_add.unsqueeze(0)], dim = 0)
                        r_all[root], e_all[root], r_new = diis_cal(r_all[root], e_all[root], diis_max_count, dtype, diis_device, dtype2)
                        trial = diis_factor * trial + (1.0 - diis_factor) * r_new.cpu().numpy()
                        del r_add, e_add, r_new
                    updated[root] = trial / metric_norm(torch.as_tensor(trial)).item()
                del sigma, error, correction
            print("%4d" % i, end = "")
            for energy in e_exc:
                print("  %11.8f" % energy, end = "")
            energy_converged = False
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                max_dE = np.abs(e_exc - previous_e_exc).max()
                energy_converged = max_dE < e_convergence
                print(f"  {max_dE:11.4e}", end = "")
            print("  %11.4e  %11.4e" % (np.max(dr_tot), np.max(residual_tot)), flush = True)
            if np.all(converged) or energy_converged:
                break
            previous_e_exc = e_exc.copy()
            vectors = updated
        print(separator, flush = True)
        for root, vector in enumerate(vectors):
            sigma = matvec(vector)
            e_exc[root] = metric_dot(vector, sigma) / metric_dot(vector, vector)
            residual = metric_norm(torch.as_tensor(sigma - e_exc[root] * vector)).item()
            converged[root] = residual < r_convergence or energy_converged
        for root in range(1, nroot):
            for previous in range(root):
                overlap = abs(metric_dot(vectors[previous], vectors[root]))
                overlap /= np.sqrt(metric_dot(vectors[previous], vectors[previous]) * metric_dot(vectors[root], vectors[root]))
                if abs(e_exc[root] - e_exc[previous]) < 10.0 * r_convergence and overlap > 1.0 - 10.0 * r_convergence:
                    converged[root] = False
                    warnings.warn("Fixed-point roots %d and %d collapsed to the same state; use Davidson for distinct roots." % (previous + 1, root + 1), RuntimeWarning)
        del r_all, e_all, sigma, dr_tot, residual_tot, updated
        if np.all(converged):
            print(" THC-sRI-CCSD right-hand excitation equations converged in", i, "iterations!", flush = True)
        else:
            print(" THC-sRI-CCSD right-hand excitation equations failed to converge within", maxiter, "iterations!", flush = True)
    print(" THC-sRI-CCSD right-hand excitation equation time: ", f"{time.time() - t_:.6f}", "s", flush = True)
    amplitudes = [vector_to_amplitudes(vector) for vector in vectors]

    print("\n exci_r: ", np.array2string(np.asarray(e_exc), formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in hartree", flush = True)
    print("         ", np.array2string(np.asarray(e_exc) * 27.211386245988, formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in eV", flush = True)
    for root in range(nroot):
        print("\n root %d converged = %s" % (root + 1, converged[root]), flush = True)
        if target is not None:
            singles = amplitudes[root][0].detach().cpu().numpy().reshape(nov)
            overlap = abs(target[0][root] @ singles)
            norm_sq = max(np.dot(singles, singles), np.finfo(singles.dtype).tiny)
            weight = np.sum(singles[target[1][root]] ** 2) / norm_sq
            print(f" {target[2][root]} overlap = {overlap:.4f}  singles weight = {weight:.4f}", flush = True)
        print_amplitudes_t1(amplitudes[root][0], name = "R")
    if not np.all(converged):
        warnings.warn("Some EE-EOM-THC-sRI-CCSD roots did not converge.", RuntimeWarning)

    # ---- outputs (dataclass) ----
    out = replace(out,
        e_exc_s = torch.as_tensor(np.asarray(e_exc), dtype = dtype2),
        r1_s = torch.stack([r1.cpu() for r1, _, _ in amplitudes]),
        R_KL_s = torch.stack([r2.cpu() for _, r2, _ in amplitudes]),
        xo_s = xo.cpu(), yv_s = yv.cpu(),
    )
    if root_data is not None:
        state['eom_converged'] = bool(np.all(converged))
    return out


# ==============================================================================
# Triplet excited-state solver: CCSDInput->(partial CCSDOutput, internal state).
# ==============================================================================

def solve_triplet_excited_states(inp, out, state):
    root_data = state.pop('eom_root', None)
    if inp.flag_davidson and root_data is None:
        return solve_eom_states(inp, out, state, singlet = False)
    dtype2 = inp.dtype2
    np_dtype = torch.empty((), dtype = dtype2).numpy().dtype
    device = inp.device

    # Unpack the workspace
    nocc = state['nocc']
    nvir = state['nvir']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    ntheta = state['ntheta']
    seed_m = max(state['seed_1'], state['seed_2'], state['seed_3']) + 1
    po = state['po']
    hv = state['hv']
    M_KL = state['M_KL']
    xo_g, yv_g, T = state['xo'], state['yv'], state['T_KL']

    if root_data is None:
        cis_guesses, cis_energies, target, fit_indices = eom_cis_guesses(inp, state, singlet = False)
        starts, previous = cis_guesses, ()
    else:
        cis_guesses, cis_energies, target, fit_indices, starts, previous = root_data
    xo, yv, core_to_amp, S_pair = eom_response_pairs(inp, state, cis_guesses, cis_energies, singlet = False, fit_indices = fit_indices)
    n_amp, n_response = core_to_amp.shape

    Foo = state['Foo_hat'].to(dtype2)
    Fov = state['Fov_hat'].to(dtype2)
    Fvv = state['Fvv_hat'].to(dtype2)
    Foo_eff = Foo + state['Foo_hat_add'].to(dtype2)
    Fvv_eff = Fvv + state['Fvv_hat_add'].to(dtype2)
    Roo_ph_a = state['Roo_ph_a']
    Rov_ph_a = state['Rov_ph_a']
    Rvo_ph_a = state['Rvo_ph_a']
    Rvv_ph_a = state['Rvv_ph_a']
    Rvo_TKL_minus_a = state['Rvo_TKL_minus_a']
    Rvo_TKL_plus_a = state['Rvo_TKL_plus_a']
    xchunk = max(1, int(state['xchunk'] * (state['n_amp'] / max(state['n_amp'], n_amp)) ** 2))
    sylvester_gaps, rotation = sylvester_spectrum(xo, yv, eo, ev, core_to_amp)
    sylvester_gaps, rotation = sylvester_gaps.to(dtype2), rotation.to(dtype2)

    nov = nocc * nvir
    ncore2 = n_response * n_response
    n_dim = nov + 2 * ncore2
    core_dual = S_pair @ core_to_amp
    O_amp, V_amp = xo @ xo.T, yv @ yv.T
    W_amp = O_amp * V_amp
    O_g, V_g = xo @ xo_g.T, yv @ yv_g.T
    WT = (O_g * V_g) @ T
    X = xo @ po.T
    Y = yv @ hv.T
    H = X * Y
    WT_H = WT @ ((xo_g @ po.T) * (yv_g @ hv.T))
    WT_H_M = WT_H @ M_KL

    # Project the dressed F leg containing only bare ov/vo integrals.
    t1 = state['t1'].to(dtype2)
    X_t1, Y_t1 = xo @ t1.T, yv @ t1
    del t1
    F_ov_po, F_ov_hv = Y_t1 @ po.T, X_t1 @ hv.T
    F_ov_M_JT = M_KL @ (H - F_ov_po * F_ov_hv).T
    F_ov_probe = ntheta_empty((ntheta, n_amp), dtype2, device, inp.cpu_offload)
    for s, e, Rov in Prefetch((Rov_ph_a,), ntheta, xchunk):
        Rov = Rov.to(dtype2).transpose(1, 2)
        projected = torch.einsum('xKi, Ki->xK', yv @ Rov, xo)
        projected -= torch.einsum('xKi, Ki->xK', X_t1 @ Rov, Y_t1)
        F_ov_probe[s:e] = projected
        del projected, Rov

    rng_m = torch.Generator(device = device)
    rng_metric = torch.Generator(device = device)
    rng_metric.manual_seed(seed_m + 1)
    rng_m.manual_seed(seed_m)
    probes_m = ntheta_empty((ntheta, n_response), dtype2, device, True)
    # Keep the RNG draws unchanged and store the metric signs as bytes.
    metric_probes = ntheta_empty((ntheta, nvir, nocc), torch.int8, device, True)
    for s in range(0, ntheta, xchunk):
        e = min(s + xchunk, ntheta)
        eta_m = 2.0 * torch.randint(0, 2, (e - s, n_response), generator = rng_m, dtype = dtype2, device = device) - 1.0
        q = 2.0 * torch.randint(0, 2, (e - s, nvir, nocc), generator = rng_metric, dtype = dtype2, device = device) - 1.0
        metric_probes[s:e] = q.to(torch.int8)
        probes_m[s:e] = eta_m
        del eta_m, q
    del rng_m, rng_metric

    def positive_response(Rp, q, xo = xo, yv = yv):
        # r+ q = (U_ai,bj - U_aj,bi) q_bj / 2, U = Phi Rp Phi.T.
        tmp = xo @ q.transpose(1, 2)
        diagonal = torch.einsum('xKa, Ka->xK', tmp, yv)
        cross = tmp @ yv.T
        return 0.5 * yv.T @ (((diagonal @ Rp.T)[:, :, None] * xo) - (Rp * cross) @ xo)

    def contract_core(core, Rov, xo_core = xo, yv_core = yv):
        # D_ai = sum_ck U_ai,ck Rov_kc; X_ai = sum_ck U_ak,ci Rov_kc.
        tmp = xo_core @ Rov
        diagonal = torch.einsum('xKa, Ka->xK', tmp, yv_core)
        direct = yv_core.T @ ((diagonal @ core.T)[:, :, None] * xo_core)
        occupied = yv_core.T @ (core * (tmp @ yv_core.T)) @ xo_core
        return direct, occupied

    def pair_projection(U, V):
        # D projects U_ai V_bj; E projects U_aj V_bi.
        Uv = yv @ U
        Vv = yv @ V
        u = torch.einsum('xKi, Ki->xK', Uv, xo)
        v = torch.einsum('xKi, Ki->xK', Vv, xo)
        HU = Uv @ xo.T
        HV = Vv @ xo.T
        direct = u.T @ v
        exchange = (HU * HV.transpose(1, 2)).sum(0)
        return direct, exchange

    def compute_F_bar(r1):
        Foo_bar = Fov @ r1
        Fvv_bar = - r1 @ Fov
        Fvo_bar = Fvv @ r1 - r1 @ Foo
        for _, _, Roo, Rov, Rvv in Prefetch((Roo_ph_a, Rov_ph_a, Rvv_ph_a), ntheta, xchunk):
            Roo, Rov, Rvv = Roo.to(dtype2), Rov.to(dtype2), Rvv.to(dtype2)
            Foo_bar -= (Rov @ r1 @ Roo).sum(0) / ntheta
            Fvv_bar -= (Rvv @ r1 @ Rov).sum(0) / ntheta
            Fvo_bar -= (Rvv @ r1 @ Roo).sum(0) / ntheta
            del Roo, Rov, Rvv
        tmp = hv @ r1 @ po.T
        Fov_bar = - po.T @ (M_KL * tmp) @ hv
        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def compute_F_bar_add(Rp, Rm):
        # Common E: contract 2 r+ and 2 r- with the same THC ovov interaction.
        tmp_m = 2.0 * Rm @ H @ M_KL
        Foo_bar_add = po.T @ ((Y * tmp_m).T @ xo)
        Fvv_bar_add = - yv.T @ (X * tmp_m) @ hv
        del tmp_m
        for _, _, q in Prefetch((metric_probes,), ntheta, xchunk):
            q = q.to(dtype2)
            response = positive_response(Rp, q)
            diagonal = torch.einsum('xAa, Aa->xA', po @ q.transpose(1, 2), hv)
            integral = hv.T @ ((diagonal @ M_KL.T)[:, :, None] * po)
            Foo_bar_add += 2.0 * (integral.transpose(1, 2) @ response).sum(0) / ntheta
            Fvv_bar_add -= 2.0 * (response @ integral.transpose(1, 2)).sum(0) / ntheta
            del q, response, diagonal, integral
        return Foo_bar_add, Fvv_bar_add

    def update_r1(r1, Rp, Rm, Fov_bar, Fvo_bar):
        _, T_I = contract_core(T, Fov_bar[None, :, :], xo_g, yv_g)
        P_I, P_I_occ = contract_core(Rp, Fov[None, :, :])
        M_I, _ = contract_core(Rm, Fov[None, :, :])
        rho1_I = - T_I[0] + P_I[0] - P_I_occ[0] + 2.0 * M_I[0]
        rho1_J = Fvo_bar
        rho1_G = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        rho1_H = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        del T_I, P_I, P_I_occ, M_I
        for _, _, Roo, Rov, Rvv in Prefetch((Roo_ph_a, Rov_ph_a, Rvv_ph_a), ntheta, xchunk):
            Roo, Rov, Rvv = Roo.to(dtype2), Rov.to(dtype2), Rvv.to(dtype2)
            Roo_bar = Rov @ r1
            Rvv_bar = - r1 @ Rov
            T_D, T_X = contract_core(T, Rov, xo_g, yv_g)
            P_D, P_X = contract_core(Rp, Rov)
            M_D, _ = contract_core(Rm, Rov)
            T_spin = 2.0 * T_D - T_X
            R_spin = P_D - P_X + 2.0 * M_D
            rho1_G += (Rvv_bar @ T_spin + Rvv @ R_spin).sum(0) / ntheta
            rho1_H -= (T_spin @ Roo_bar + R_spin @ Roo).sum(0) / ntheta
            del Roo, Rov, Rvv, Roo_bar, Rvv_bar, T_D, T_X, P_D, P_X, M_D, T_spin, R_spin
        return rho1_G + rho1_H + rho1_I + rho1_J

    def update_r2(r1, Rp, Rm, Foo_bar, Fvv_bar):
        Fv = O_amp * (yv @ Fvv_eff @ yv.T)
        Fo = V_amp * (xo @ Foo_eff.T @ xo.T)
        Fvb = O_g * (yv @ Fvv_bar @ yv_g.T)
        Fob = V_g * (xo @ Foo_bar.T @ xo_g.T)
        rho_m_E = - W_amp @ Rm @ (Fv - Fo).T
        rho_m_E -= rho_m_E.T.clone()
        com_m_E = 0.5 * WT @ (Fvb - Fob).T
        com_m_E -= com_m_E.T.clone()
        # Common D, 2*r-_{jk}^{bc}*t_{il}^{ad}*(kc|ld): all THC.
        com_m_D = 2.0 * WT_H_M @ ((W_amp @ Rm) @ H).T
        com_m_D -= com_m_D.T.clone()
        rho_p_A = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_p_B = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_p_C = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_p_E = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_p_F = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_m_A = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_m_B = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_m_C = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_m_F = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        com_p_B = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        com_p_D = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        com_p_E = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        com_p_F = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        com_m_B = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        com_m_F = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        del Fv, Fo, Fvb, Fob
        # Replace the ovov-only direct response using the same sRI probes.
        X_r1, Y_r1 = xo @ r1.T, yv @ r1
        J_bar_ov = -((Y_r1 @ po.T) * F_ov_hv + F_ov_po * (X_r1 @ hv.T))
        F_ov_correction = F_ov_M_JT.T @ J_bar_ov.T
        del J_bar_ov
        Rm_dual = Rm @ core_dual
        buffers = (Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a, F_ov_probe)
        for s, e, Roo, Rov, Rvo, Rvv, Tm, Tp, P_ov in Prefetch(buffers, ntheta, xchunk):
            Roo, Rov, Rvo, Rvv, Tm, Tp = [q.to(dtype2) for q in (Roo, Rov, Rvo, Rvv, Tm, Tp)]
            Roo_bar = Rov @ r1
            Rvv_bar = - r1 @ Rov
            Rvo_h = Rvv @ r1
            Rvo_p = - r1 @ Roo
            eta_m = probes_m[s:e]
            PR = metric_probes[s:e].to(dtype2)
            PL = positive_response(Rp, PR)
            ML = yv.T @ ((eta_m @ Rm_dual.T)[:, :, None] * xo)
            MR = yv.T @ ((eta_m @ core_to_amp.T)[:, :, None] * xo)
            Ao = V_amp * (xo @ Roo.transpose(1, 2) @ xo.T)
            Av = O_amp * (yv @ Rvv @ yv.T)
            Ao_g = V_g * (xo @ Roo.transpose(1, 2) @ xo_g.T)
            Aob_g = V_g * (xo @ Roo_bar.transpose(1, 2) @ xo_g.T)
            Av_g = O_g * (yv @ Rvv @ yv_g.T)
            Avb_g = O_g * (yv @ Rvv_bar @ yv_g.T)

            # A1-/A2-/B- retain deterministic cores with sampled integral legs.
            tmp = 0.5 * (Ao_g @ T @ Aob_g.transpose(1, 2) - Aob_g @ T @ Ao_g.transpose(1, 2))
            rho_m_A += (tmp - Ao @ Rm @ Ao.transpose(1, 2)).sum(0) / ntheta
            rho_m_B -= (Av @ Rm @ Av.transpose(1, 2)).sum(0) / ntheta

            # C-: barred T2 and the two distinct R- occupied connections.
            tmp = 0.5 * (Avb_g @ T @ Ao_g.transpose(1, 2) - Av_g @ T @ Aob_g.transpose(1, 2))
            tmp += Av @ Rm @ Ao.transpose(1, 2)
            joint = (yv @ Rvv @ yv.T) * (xo @ Roo.transpose(1, 2) @ xo.T)
            tmp -= joint @ Rm.T @ W_amp.T
            tmp = tmp.sum(0)
            rho_m_C += (tmp - tmp.T) / ntheta

            # F+/F- and common F keep all r1 dependence in the barred RI leg.
            D, E = pair_projection(Rvo, Rvo_h)
            Dt, Et = pair_projection(Rvo_h, Rvo)
            rho_p_F += 0.5 * (D + Dt - E - Et) / ntheta
            rho_m_F += 0.5 * (D - Dt) / ntheta
            D, E = pair_projection(Rvo, Rvo_p)
            com_p_F += 0.5 * (D + D.T - E - E.T) / ntheta
            com_m_F += 0.5 * (D - D.T) / ntheta
            P_bar_ov = -torch.einsum('xKi, Ki->xK', X_t1 @ Rov.transpose(1, 2), Y_r1)
            P_bar_ov -= torch.einsum('xKi, Ki->xK', X_r1 @ Rov.transpose(1, 2), Y_t1)
            F_ov_correction.addmm_(P_ov.T, P_bar_ov, alpha = -1.0 / ntheta)
            del P_ov, P_bar_ov

            # Common B-/D1-: two-sided transforms of the deterministic T2 core.
            tmp = 0.5 * Av_g @ T @ Avb_g.transpose(1, 2)
            tmp = tmp.sum(0)
            com_m_B += (tmp - tmp.T) / ntheta
            right = (yv @ Rvv_bar @ yv_g.T) * (xo @ Roo.transpose(1, 2) @ xo_g.T)
            right += (yv @ Rvv @ yv_g.T) * (xo @ Roo_bar.transpose(1, 2) @ xo_g.T)
            tmp = - 0.5 * WT @ right.transpose(1, 2)
            tmp = tmp.sum(0)
            com_m_D += (tmp - tmp.T) / ntheta
            del Ao, Av, Ao_g, Aob_g, Av_g, Avb_g, joint, right

            # Common D1 direct and D2 exchange share fully contracted T2 densities.
            T_D, T_X = contract_core(T, Rov, xo_g, yv_g)
            Z = T_D - 0.5 * T_X
            D, E = pair_projection(Z, Rvo_p + Rvo_h)
            com_p_D += (D + D.T - E - E.T) / ntheta
            com_m_D += (D - D.T) / ntheta

            # Common D3 bare: physical r+ and r- cores remain deterministic.
            P_D, P_X = contract_core(Rp, Rov)
            M_D, _ = contract_core(Rm, Rov)
            R_D = 0.5 * (P_D - P_X) + M_D
            D, E = pair_projection(Rvo, R_D)
            com_p_D += (D + D.T - E - E.T) / ntheta
            com_m_D += (D - D.T) / ntheta

            # Common D3 exchange, positive output/source: sRI avoids the THC cycle.
            D, E = pair_projection(T_X, 0.5 * (P_D - P_X))
            com_p_D -= (D + D.T - E - E.T) / ntheta
            del T_D, T_X, P_D, P_X, M_D, R_D, Z, eta_m

            # A2+: apply the oo integral legs to both sampled occupied factors.
            Uo = PL @ Roo
            Vo = PR @ Roo
            D, E = pair_projection(Uo, Vo)
            Dt, Et = pair_projection(Vo, Uo)
            rho_p_A += 0.25 * (D + Dt - E - Et) / ntheta
            # B+: apply the vv integral legs to both sampled virtual factors.
            Uv = Rvv @ PL
            Vv = Rvv @ PR
            D, E = pair_projection(Uv, Vv)
            Dt, Et = pair_projection(Vv, Uv)
            rho_p_B += 0.25 * (D + Dt - E - Et) / ntheta
            del Uo, Vo, Uv, Vv

            # C+ bare: r+_{jk}^{bc} times the vv/oo integral block.
            D1, E1 = pair_projection(Rvv @ PR @ Roo, PL)
            D2, E2 = pair_projection(Rvv @ PL @ Roo, PR)
            D3, E3 = pair_projection(Rvv @ PR, PL @ Roo)
            D4, E4 = pair_projection(Rvv @ PL, PR @ Roo)
            tmp = D1 + D2 + D3 + D4 - E1 - E2 - E3 - E4
            rho_p_C -= 0.25 * (tmp + tmp.T) / ntheta

            # E+: effective Fock matrices remain deterministic; R+ is sampled.
            ZL = Fvv_eff @ PL - PL @ Foo_eff
            ZR = Fvv_eff @ PR - PR @ Foo_eff
            D1, E1 = pair_projection(PL, ZR)
            D2, E2 = pair_projection(PR, ZL)
            tmp = D1 + D2 - E1 - E2
            rho_p_E += 0.25 * (tmp + tmp.T) / ntheta
            del ZL, ZR

            # Common D3 with r-: sample r-, retain deterministic T2 and ovov THC.
            for sign_r, U, B in ((0.5, ML, MR), (-0.5, MR, ML)):
                diagonal = torch.einsum('xAa, Aa->xA', po @ B.transpose(1, 2), hv)
                Kd = po.T @ ((diagonal @ M_KL.T)[:, :, None] * hv)
                Td, _ = contract_core(T, Kd, xo_g, yv_g)
                D, E = pair_projection(2.0 * Td, U)
                com_p_D += sign_r * (D + D.T - E - E.T) / ntheta
                cross = po @ B.transpose(1, 2) @ hv.T
                Ke = po.T @ (M_KL * cross).transpose(1, 2) @ hv
                Td, _ = contract_core(T, Ke, xo_g, yv_g)
                D, E = pair_projection(Td, U)
                com_p_D -= sign_r * (D + D.T - E - E.T) / ntheta
                com_m_D -= sign_r * (D - D.T) / ntheta
                _, Tx = contract_core(T, Kd, xo_g, yv_g)
                D, E = pair_projection(Tx, U)
                com_p_D -= sign_r * (D + D.T - E - E.T) / ntheta
                com_m_D -= sign_r * (D - D.T) / ntheta

            # Common D3 direct with r+, negative output: retain T2 and ovov THC.
            for U, B in ((PL, PR), (PR, PL)):
                diagonal = torch.einsum('xAa, Aa->xA', po @ B.transpose(1, 2), hv)
                Kd = po.T @ ((diagonal @ M_KL.T)[:, :, None] * hv)
                Td, _ = contract_core(T, Kd, xo_g, yv_g)
                D, _ = pair_projection(Td, U)
                right = (yv @ (U @ po.T)) * (xo @ (hv @ B).transpose(1, 2))
                tmp = 0.5 * (D - (WT_H_M @ right.transpose(1, 2)).sum(0))
                com_m_D += (tmp - tmp.T) / ntheta

            # Ground-state spectral branches use seed_2, independently of all R2 probes.
            for sign_t, G in ((1.0, Tp), (-1.0, Tm)):
                # A1+ and C1+: occupied exchange prevents a cubic deterministic T2 path.
                D1, E1 = pair_projection(G @ Roo, G @ Roo_bar)
                D2, E2 = pair_projection(G @ Roo_bar, G @ Roo)
                rho_p_A += 0.5 * sign_t * (D1 + D2 - E1 - E2) / ntheta
                D1, E1 = pair_projection(Rvv_bar @ G, G @ Roo)
                D2, E2 = pair_projection(Rvv @ G, G @ Roo_bar)
                tmp = D1 + D2 - E1 - E2
                rho_p_C -= 0.5 * sign_t * (tmp + tmp.T) / ntheta

                # Common B+/D1 exchange+/E+ are explicit projected pair products.
                D, E = pair_projection(Rvv @ G, Rvv_bar @ G)
                com_p_B += 0.5 * sign_t * (D + D.T - E - E.T) / ntheta
                D, E = pair_projection(G, Rvv_bar @ G @ Roo + Rvv @ G @ Roo_bar)
                tmp = D - E
                com_p_D -= 0.5 * sign_t * (tmp + tmp.T) / ntheta
                D, E = pair_projection(G, Fvv_bar @ G - G @ Foo_bar)
                com_p_E += 0.5 * sign_t * (D + D.T - E - E.T) / ntheta

                # A2+ quadratic: independently sampled integral, T2 and R+ factors.
                OG = Rov @ G
                Uo = PL @ OG
                Vo = PR @ OG
                D, E = pair_projection(Uo, Vo)
                Dt, Et = pair_projection(Vo, Uo)
                rho_p_A += 0.25 * sign_t * (D + Dt - E - Et) / ntheta
                # A3+ quadratic: the virtual transforms are GQ instead of QG.
                YG = G @ Rov
                Uv = YG @ PL
                Vv = YG @ PR
                D, E = pair_projection(Uv, Vv)
                Dt, Et = pair_projection(Vv, Uv)
                rho_p_A += 0.25 * sign_t * (D + Dt - E - Et) / ntheta
                del Uo, Vo, Uv, Vv

                # C+ quadratic: the same R+ vv/oo contraction with GQ and QG.
                D1, E1 = pair_projection(YG @ PR @ OG, PL)
                D2, E2 = pair_projection(YG @ PL @ OG, PR)
                D3, E3 = pair_projection(YG @ PR, PL @ OG)
                D4, E4 = pair_projection(YG @ PL, PR @ OG)
                tmp = D1 + D2 + D3 + D4 - E1 - E2 - E3 - E4
                rho_p_C += 0.25 * sign_t * (tmp + tmp.T) / ntheta

                # Common D3 with r+: T2 is sampled; R+ and ovov THC remain deterministic.
                diagonal = torch.einsum('xAa, Aa->xA', po @ G.transpose(1, 2), hv)
                Kd = po.T @ ((diagonal @ M_KL.T)[:, :, None] * hv)
                Pd, Px = contract_core(Rp, Kd)
                D, E = pair_projection(G, Pd - Px)
                com_p_D += sign_t * (D + D.T - E - E.T) / ntheta
                cross = hv @ G @ po.T
                Ke = po.T @ (M_KL * cross) @ hv
                Pd, Px = contract_core(Rp, Ke)
                D, E = pair_projection(G, 0.5 * (Pd - Px))
                com_p_D -= sign_t * (D + D.T - E - E.T) / ntheta
                com_m_D -= sign_t * (D - D.T) / ntheta

                GP = G @ po.T
                HG = hv @ G
                qG = (yv @ GP) * (xo @ HG.transpose(1, 2))
                # A2-/A3-/C-: ovov THC is retained; T2 and R- are independently sampled.
                for sign_r, U, B in ((0.5, ML, MR), (-0.5, MR, ML)):
                    UP = U @ po.T
                    BP = B @ po.T
                    HU = hv @ U
                    HB = hv @ B
                    qU = (yv @ UP) * (xo @ HG.transpose(1, 2))
                    qB = (yv @ BP) * (xo @ HG.transpose(1, 2))
                    # A2-: r-_kl^ab times t_ij^cd (kc|ld).
                    tmp = qU @ M_KL @ qB.transpose(1, 2)
                    qU = (yv @ GP) * (xo @ HU.transpose(1, 2))
                    qB = (yv @ GP) * (xo @ HB.transpose(1, 2))
                    # A3-: t_kl^ab times r-_ij^cd (kc|ld).
                    tmp += qU @ M_KL @ qB.transpose(1, 2)
                    rho_m_A -= sign_t * sign_r * tmp.sum(0) / ntheta
                    left = (yv @ GP) * (xo @ HU.transpose(1, 2))
                    right = (yv @ BP) * (xo @ HG.transpose(1, 2))
                    tmp = - (left @ M_KL @ right.transpose(1, 2)).sum(0)
                    cross = po @ B.transpose(1, 2) @ hv.T
                    Z = GP @ (M_KL * cross.transpose(1, 2)) @ HG
                    D, _ = pair_projection(Z, U)
                    tmp += D
                    rho_m_C += sign_t * sign_r * (tmp - tmp.T) / ntheta

                # Common D3 exchange with r+, negative output: keep ovov THC.
                for U, B in ((PL, PR), (PR, PL)):
                    diagonal = torch.einsum('xAa, Aa->xA', po @ B.transpose(1, 2), hv)
                    Z = GP @ ((diagonal @ M_KL.T)[:, :, None] * HG)
                    D, _ = pair_projection(Z, U)
                    right = (yv @ (U @ po.T)) * (xo @ (hv @ B).transpose(1, 2))
                    tmp = D - (qG @ M_KL @ right.transpose(1, 2)).sum(0)
                    tmp *= - 0.25 * sign_t
                    com_m_D += (tmp - tmp.T) / ntheta

            del Roo, Rov, Rvo, Rvv, Tm, Tp, Roo_bar, Rvv_bar, Rvo_h, Rvo_p, PL, PR, ML, MR

        del Rm_dual
        rho_p = rho_p_A + rho_p_B + rho_p_C + rho_p_E + rho_p_F + com_p_B + com_p_D + com_p_E + com_p_F
        rho_m = rho_m_A + rho_m_B + rho_m_C + rho_m_E + rho_m_F + com_m_B + com_m_D + com_m_E + com_m_F
        rho_p += 0.5 * (F_ov_correction + F_ov_correction.T)
        rho_m += 0.5 * (F_ov_correction - F_ov_correction.T)
        return rho_p, rho_m

    def physical_projection(Rp, Rm = None, xo_right = xo, yv_right = yv):
        # F_q(R+) = r+ q; the same probes give a positive semidefinite Gram map.
        same_basis = xo_right is xo and yv_right is yv
        block = max(1, int(xchunk * (n_amp / max(n_amp, len(xo_right))) ** 2))
        positive = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        for _, _, q in Prefetch((metric_probes,), ntheta, block):
            q = q.to(dtype2)
            tmp = xo @ q.transpose(1, 2)
            diagonal = torch.einsum('xKa, Ka->xK', tmp, yv)
            cross = tmp @ yv.T
            if same_basis:
                response = 0.5 * yv.T @ (((diagonal @ Rp.T)[:, :, None] * xo) - (Rp * cross) @ xo)
            else:
                response = positive_response(Rp, q, xo_right, yv_right)
            projection = yv @ response
            diagonal_response = torch.einsum('xKi, Ki->xK', projection, xo)
            adjoint = diagonal_response.T @ diagonal - ((projection @ xo.T) * cross).sum(0)
            positive += 0.25 * (adjoint + adjoint.T) / ntheta
            del q, tmp, diagonal, cross, response, projection, diagonal_response, adjoint
        negative = None
        if Rm is not None:
            overlap = S_pair if same_basis else (xo @ xo_right.T) * (yv @ yv_right.T)
            negative = overlap @ Rm @ overlap.T
        return positive, negative

    excluded = eom_deflation(previous, xo, yv, core_to_amp, inp, physical_projection = physical_projection)
    if excluded is not None:
        excluded = excluded.numpy()

    def positive_metric(core):
        core = 0.5 * (core + core.T)
        if torch.count_nonzero(core) == 0:
            return torch.zeros_like(core)
        raw = core_to_amp @ core @ core_to_amp.T
        projected, _ = physical_projection(raw)
        projected = core_to_amp.T @ projected @ core_to_amp
        return 0.5 * (projected + projected.T)

    def unpack(vector):
        tensor = torch.as_tensor(np.array(vector, copy = True), dtype = dtype2, device = device)
        r1 = tensor[:nov].reshape(nvir, nocc)
        rp = tensor[nov:nov + ncore2].reshape(n_response, n_response)
        rm = tensor[nov + ncore2:].reshape(n_response, n_response)
        rp = core_to_amp @ rp @ core_to_amp.T
        rm = core_to_amp @ rm @ core_to_amp.T
        return r1, 0.5 * (rp + rp.T), 0.5 * (rm - rm.T)

    def pack(r1, rp, rm):
        rp = core_to_amp.T @ rp @ core_to_amp
        rm = core_to_amp.T @ rm @ core_to_amp
        return torch.cat((r1.reshape(-1), rp.reshape(-1), rm.reshape(-1))).detach().cpu().numpy()

    def metric(vector):
        if not np.any(vector[nov:]):
            result = vector.astype(np_dtype, copy = True)
        else:
            r1, rp, rm = unpack(vector)
            gp, gm = physical_projection(rp, rm)
            result = pack(r1, gp, gm)
        if excluded is not None:
            result -= excluded.T @ (excluded @ result)
        return result

    def dot(first, second):
        return float(np.dot(first, metric(second)))

    def norm(vector):
        return np.sqrt(max(dot(vector, vector), 0.0))

    def matvec(vector):
        r1, Rp, Rm = unpack(vector)
        Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar(r1)
        rho1 = update_r1(r1, Rp, Rm, Fov_bar, Fvo_bar)
        dFoo, dFvv = compute_F_bar_add(Rp, Rm)
        rhop, rhom = update_r2(r1, Rp, Rm, Foo_bar + dFoo, Fvv_bar + dFvv)
        result = pack(rho1, 0.5 * (rhop + rhop.T), -0.5 * (rhom - rhom.T))
        if excluded is not None:
            result -= excluded.T @ (excluded @ result)
        return result

    def correction(residual, omega):
        tensor = torch.as_tensor(residual.copy(), dtype = dtype2, device = device)
        r1 = tensor[:nov].reshape(nvir, nocc)
        Rp = tensor[nov:nov + ncore2].reshape(n_response, n_response)
        Rm = tensor[nov + ncore2:].reshape(n_response, n_response)
        # Drop exchange only in the positive-channel preconditioner, which has a half-weight.
        dp = solve_sylvester(Rp + Rp.T, sylvester_gaps, omega, rotation)
        dm = solve_sylvester(0.5 * (Rm - Rm.T), sylvester_gaps, omega, rotation)
        denominator = Dai + omega
        floor = torch.finfo(dtype2).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
        return torch.cat(((r1 / denominator).reshape(-1), dp.reshape(-1), dm.reshape(-1))).detach().cpu().numpy()

    nphysical = nov + nocc * (nocc - 1) * nvir * (nvir - 1) // 4 + nov * (nov - 1) // 2
    nroot = min(inp.nroot, nphysical, nov + n_response * (n_response - 1))
    if nroot < 1:
        raise ValueError('Triplet calculation requires at least one root and a nonempty excitation space')
    if target is not None and len(target[0]) != nroot:
        raise ValueError('The Triplet space has fewer independent roots than requested targets')
    lindep = max(100.0 * np.finfo(np_dtype).eps, 1.0e-12)

    def orthogonalize(vector, basis, metric_basis):
        vector = vector.copy()
        if excluded is not None:
            vector -= excluded.T @ (excluded @ vector)
        overlap = metric(vector)
        for _ in range(2):
            for previous, previous_overlap in zip(basis, metric_basis):
                coefficient = np.dot(previous, overlap)
                vector -= coefficient * previous
                overlap -= coefficient * previous_overlap
        physical_sq = float(np.dot(vector, overlap))
        length = np.sqrt(max(physical_sq, 0.0))
        if not np.isfinite(length) or length <= lindep or physical_sq <= lindep ** 2:
            return None, None
        return vector / length, overlap / length

    guesses = [
        np.concatenate((column.astype(np_dtype, copy = False), np.zeros(2 * ncore2, dtype = np_dtype)))
        for column in starts
    ]
    if not inp.flag_davidson:
        guesses = mix_cis_guesses(guesses, nroot)
    basis = []
    metric_basis = []
    for guess in guesses:
        vector, overlap = orthogonalize(guess, basis, metric_basis)
        if vector is not None:
            basis.append(vector)
            metric_basis.append(overlap)
        if not inp.flag_davidson and len(basis) == nroot:
            break
    for index in np.argsort((-Dai).cpu().numpy().reshape(-1)):
        if len(basis) >= nroot:
            break
        vector = np.zeros(n_dim, dtype = np_dtype)
        vector[index] = 1.0
        vector, overlap = orthogonalize(vector, basis, metric_basis)
        if vector is not None:
            basis.append(vector)
            metric_basis.append(overlap)
    for channel in range(2):
        if len(basis) >= nroot:
            break
        for K in range(n_response):
            if len(basis) >= nroot:
                break
            for L in range(K + 1, n_response):
                vector = np.zeros(n_dim, dtype = np_dtype)
                core = vector[nov + channel * ncore2:nov + (channel + 1) * ncore2].reshape(n_response, n_response)
                core[K, L], core[L, K] = 1.0, 1.0 if channel == 0 else -1.0
                if channel == 0:
                    core[:] = positive_metric(torch.as_tensor(core.copy(), dtype = dtype2, device = device)).detach().cpu().numpy()
                vector, overlap = orthogonalize(vector, basis, metric_basis)
                if vector is not None:
                    basis.append(vector)
                    metric_basis.append(overlap)
                if len(basis) >= nroot:
                    break
    if len(basis) < nroot:
        raise RuntimeError('The retained THC triplet space has fewer independent vectors than requested roots')

    # ---- excitation-energy iterations ----
    t_ = time.time()

    maxiter = inp.maxiter
    e_convergence = inp.e_convergence
    r_convergence = inp.r_convergence

    converged = np.zeros(nroot, dtype = bool)
    if inp.flag_davidson:
        print("\n starting THC-sRI-CCSD triplet Davidson solver", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += f" {'max_dE':^11}   {'ave_res':^10}"
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        sigma_basis = [matvec(vector) for vector in basis]
        max_space = max(40, 20 * nroot)
        previous_e_exc = None
        previous_matched = np.zeros(nroot, dtype = bool)
        for iteration in range(1, maxiter + 1):
            V, AV = np.stack(basis, axis = 1), np.stack(sigma_basis, axis = 1)
            GV = np.stack(metric_basis, axis = 1)
            # Remove unresolved physical directions in the small projected overlap.
            G_sub = V.T @ GV
            G_sub = 0.5 * (G_sub + G_sub.T)
            overlap_values, overlap_vectors = np.linalg.eigh(G_sub)
            overlap_cutoff = max(inp.rcond_g, 100.0 * np.finfo(np_dtype).eps) * np.max(np.abs(overlap_values))
            if overlap_values[0] < -overlap_cutoff:
                raise RuntimeError('Triplet Davidson subspace overlap has negative eigenvalues')
            retained = overlap_values > overlap_cutoff
            if np.count_nonzero(retained) < nroot:
                raise RuntimeError('Triplet Davidson subspace has too few independent physical directions')
            transform = overlap_vectors[:, retained] / np.sqrt(overlap_values[retained])[None, :]
            energies, coefficients = eig(transform.T @ (V.T @ AV) @ transform)
            cross = None if previous_e_exc is None else (np.stack(vectors) @ GV) @ transform
            singles_basis = None if target is None else V[:nov] @ transform
            e_exc, selected, matched, recovery = davidson_root_selection(
                energies, coefficients, nroot, previous_e_exc, cross,
                debug = inp.m_debug, label = "Triplet", iteration = iteration, target = target, singles_basis = singles_basis)
            ritz_weights = transform @ selected
            ritz = V @ ritz_weights
            ritz_sigma = AV @ ritz_weights
            ritz_metric = GV @ ritz_weights[:, :nroot]
            max_dE = np.inf if previous_e_exc is None else np.abs(e_exc - previous_e_exc).max()
            energy_converged = np.all(matched & previous_matched) and max_dE < e_convergence
            vectors = [ritz[:, root].copy() for root in range(nroot)]
            residuals = [ritz_sigma[:, root] - e_exc[root] * ritz_metric[:, root] for root in range(nroot)]
            residual_norms = np.array([np.linalg.norm(residual) for residual in residuals])
            refresh_sigma = False
            cached_converged = residual_norms < r_convergence
            if np.any(cached_converged) or energy_converged or iteration == maxiter:
                for root in range(nroot):
                    residuals[root] = matvec(vectors[root]) - e_exc[root] * metric(vectors[root])
                    residual_norms[root] = np.linalg.norm(residuals[root])
                refresh_sigma = np.any(cached_converged & (residual_norms >= r_convergence))
            converged = matched & ((residual_norms < r_convergence) | energy_converged)
            print(f"{iteration:4d}", end = "")
            for energy in e_exc:
                print(f"  {energy:11.8f}", end = "")
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                print(f"  {max_dE:11.4e}", end = "")
            previous_e_exc = e_exc.copy()
            previous_matched = matched
            print(f"   {residual_norms.mean():10.4e}", flush = True)
            if np.all(converged) or iteration == maxiter:
                break
            corrections = []
            correction_metrics = []
            for root in range(nroot):
                if not converged[root]:
                    vector, overlap = orthogonalize(correction(residuals[root], e_exc[root]), basis + corrections, metric_basis + correction_metrics)
                    if vector is not None:
                        corrections.append(vector)
                        correction_metrics.append(overlap)
            for mode, value in recovery:
                weight = transform @ mode
                shift = value * weight
                for right, left in ((weight.real, shift.real), (weight.imag, shift.imag)):
                    outside = AV @ right - GV @ left
                    vector, overlap = orthogonalize(correction(outside, value.real), basis + corrections, metric_basis + correction_metrics)
                    if vector is not None:
                        corrections.append(vector)
                        correction_metrics.append(overlap)
            if not corrections:
                warnings.warn('Triplet Davidson subspace cannot be expanded further.', RuntimeWarning)
                break
            if refresh_sigma or len(basis) + len(corrections) > max_space:
                basis, metric_basis = [], []
                for vector in ritz.T:
                    candidate, overlap = orthogonalize(vector, basis, metric_basis)
                    if candidate is not None:
                        basis.append(candidate)
                        metric_basis.append(overlap)
                sigma_basis = [matvec(vector) for vector in basis]
                previous_corrections, corrections = corrections, []
                correction_metrics = []
                for vector in previous_corrections:
                    candidate, overlap = orthogonalize(vector, basis + corrections, metric_basis + correction_metrics)
                    if candidate is not None:
                        corrections.append(candidate)
                        correction_metrics.append(overlap)
            for vector, overlap in zip(corrections, correction_metrics):
                basis.append(vector)
                sigma_basis.append(matvec(vector))
                metric_basis.append(overlap)
    else:
        vectors = basis
        history = [[] for _ in range(nroot)]
        errors = [[] for _ in range(nroot)]
        previous_e_exc = None
        dr_tot = np.empty(nroot)
        print("\n starting THC-sRI-CCSD triplet right-hand excitation iterations", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "   max_dE       max_dr      max_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        for iteration in range(1, maxiter + 1):
            use_diis = inp.flag_diis and iteration >= 4
            if use_diis and iteration == 4:
                print("  start DIIS", flush = True)
            e_exc = np.empty(nroot, dtype = np_dtype)
            updated = []
            residual_norms = np.empty(nroot)
            for root, vector in enumerate(vectors):
                sigma = matvec(vector)
                e_exc[root] = np.dot(vector, sigma) / dot(vector, vector)
                residual = sigma - e_exc[root] * metric(vector)
                residual_norms[root] = np.linalg.norm(residual)
                if residual_norms[root] < r_convergence:
                    trial = vector
                    dr_tot[root] = 0.0
                else:
                    step = correction(residual, e_exc[root])
                    trial = vector + step
                    dr_tot[root] = norm(step)
                    del step
                if use_diis and residual_norms[root] >= r_convergence:
                    history[root].append(trial.copy())
                    errors[root].append(residual)
                    history[root] = history[root][-inp.diis_max_count:]
                    errors[root] = errors[root][-inp.diis_max_count:]
                    states = torch.as_tensor(np.stack(history[root]), dtype = dtype2)
                    residual_history = torch.as_tensor(np.stack(errors[root]), dtype = dtype2)
                    states, residual_history, extrapolated = diis_cal(states, residual_history, inp.diis_max_count, dtype2, torch.device('cpu'), dtype2)
                    history[root] = list(states.numpy().copy())
                    errors[root] = list(residual_history.numpy().copy())
                    trial = inp.diis_factor * trial + (1.0 - inp.diis_factor) * extrapolated.numpy()
                length = norm(trial)
                if not np.isfinite(length) or length <= lindep:
                    raise RuntimeError('Triplet fixed-point update has a zero or nonfinite physical norm')
                updated.append(trial / length)
            converged = residual_norms < r_convergence
            print("%4d" % iteration, end = "")
            for energy in e_exc:
                print("  %11.8f" % energy, end = "")
            energy_converged = False
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                max_dE = np.abs(e_exc - previous_e_exc).max()
                energy_converged = max_dE < e_convergence
                print(f"  {max_dE:11.4e}", end = "")
            print("  %11.4e  %11.4e" % (np.max(dr_tot), np.max(residual_norms)), flush = True)
            previous_e_exc = e_exc.copy()
            if np.all(converged) or energy_converged or iteration == maxiter:
                break
            vectors = updated
    print(separator, flush = True)

    # Recompute every final residual independently of the subspace cache.
    for root, vector in enumerate(vectors):
        sigma = matvec(vector)
        e_exc[root] = np.dot(vector, sigma) / dot(vector, vector)
        residual = np.linalg.norm(sigma - e_exc[root] * metric(vector))
        converged[root] = residual < r_convergence or energy_converged
        if inp.flag_davidson and not matched[root]:
            converged[root] = False
    for root in range(1, nroot):
        for previous in range(root):
            if abs(e_exc[root] - e_exc[previous]) < 10.0 * r_convergence and abs(dot(vectors[root], vectors[previous])) > 1.0 - 10.0 * r_convergence:
                converged[root] = False
                warnings.warn('Triplet roots collapsed to the same state; use Davidson for distinct roots.', RuntimeWarning)
    if inp.flag_davidson:
        if np.all(converged):
            print(" THC-sRI-CCSD Davidson solver converged in", iteration, "iterations!", flush = True)
        else:
            print(" THC-sRI-CCSD Davidson solver did not converge after", iteration, "iterations!", flush = True)
    elif np.all(converged):
        print(" THC-sRI-CCSD right-hand excitation equations converged in", iteration, "iterations!", flush = True)
    else:
        print(" THC-sRI-CCSD right-hand excitation equations failed to converge within", maxiter, "iterations!", flush = True)
    order = np.arange(nroot) if target is not None else np.argsort(e_exc)
    amplitudes = [unpack(vectors[root]) for root in order]
    print(" THC-sRI-CCSD right-hand excitation equation time: ", f"{time.time() - t_:.6f}", "s", flush = True)

    print("\n exci_r: ", np.array2string(e_exc[order], formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in hartree", flush = True)
    print("         ", np.array2string(e_exc[order] * 27.211386245988, formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in eV", flush = True)
    for root in range(nroot):
        print("\n root %d converged = %s" % (root + 1, converged[order[root]]), flush = True)
        if target is not None:
            singles = amplitudes[root][0].detach().cpu().numpy().reshape(nov)
            overlap = abs(target[0][root] @ singles)
            norm_sq = max(np.dot(singles, singles), np.finfo(singles.dtype).tiny)
            weight = np.sum(singles[target[1][root]] ** 2) / norm_sq
            print(f" {target[2][root]} overlap = {overlap:.4f}  singles weight = {weight:.4f}", flush = True)
        print_amplitudes_t1(amplitudes[root][0], name = "R")
    if not np.all(converged):
        warnings.warn('Some triplet EE-EOM-THC-sRI-CCSD roots did not converge.', RuntimeWarning)
    e_exc = e_exc[order]

    # ---- outputs (dataclass) ----
    out = replace(out,
        e_exc_t = torch.as_tensor(np.asarray(e_exc), dtype = dtype2),
        r1_t = torch.stack([r1.cpu() for r1, _, _ in amplitudes]),
        R_KL_t = torch.stack([torch.stack((Rp.cpu(), Rm.cpu())) for _, Rp, Rm in amplitudes]),
        xo_t = xo.cpu(), yv_t = yv.cpu(),
    )
    if root_data is not None:
        state['eom_converged'] = bool(np.all(converged))
    return out


# =====================================================================
# Ground-state Lagrangian multiplier: solve the Lambda equations with the
# converged T1-transformed integrals of the ground-state calculation.
# =====================================================================

def solve_ground_state_multiplier(inp, out, state):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
    m_print = inp.m_print

    # unpack the workspace
    mf = state['mf']
    nocc = state['nocc']
    nvir = state['nvir']
    nmo = state['nmo']
    o = state['o']
    v = state['v']
    ncore = state['ncore']
    C = state['C']
    Cocc = state['Cocc']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    t1 = state['t1']
    ntheta = state['ntheta']
    seed_index = state['seed_index']
    po = state['po']
    hv = state['hv']
    M_KL = state['M_KL']
    xo = state['xo']
    yv = state['yv']
    T_KL = state['T_KL']
    n_amp = state['n_amp']
    sylvester_vectors = state['sylvester_vectors']
    sylvester_gaps = state['sylvester_gaps']
    Foo_hat = state['Foo_hat'].to(dtype2)
    Fov_hat = state['Fov_hat'].to(dtype2)
    Fvv_hat = state['Fvv_hat'].to(dtype2)
    Foo_hat_add = state['Foo_hat_add'].to(dtype2)
    Fvv_hat_add = state['Fvv_hat_add'].to(dtype2)
    Roo_ph_a = state['Roo_ph_a']
    Rov_ph_a = state['Rov_ph_a']
    Rvo_ph_a = state['Rvo_ph_a']
    Rvv_ph_a = state['Rvv_ph_a']
    Rvo_TKL_minus_a = state['Rvo_TKL_minus_a']
    Rvo_TKL_plus_a = state['Rvo_TKL_plus_a']
    xchunk = state['xchunk']

    state.clear()

    def update_l1(l1, L_KL, Foo_hat_add, Fvv_hat_add, dtype2):
        l1 = l1.to(dtype2)

        ### l1 contributions ###
        rhs1 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        rhs1_sri_r1 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        rhs1_sri_r2 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)

        l2lt2_oo = torch.zeros((nocc, nocc), dtype = dtype2, device = device)
        l2lt2_vv = torch.zeros((nvir, nvir), dtype = dtype2, device = device)

        ## rhs1_sri_r1 ##
        for _, _, Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p in Prefetch(
            (Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a), ntheta, xchunk):
            Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p = [q.to(dtype2) for q in (Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p)]

            # 1-4
            i_Q_1 = torch.sum(l1 * Rvo, dim = (1, 2))
            rhs1_sri_r1 += (2.0 * i_Q_1[:, None, None] * Rov.transpose(1, 2) - Rvv.transpose(1, 2) @ l1 @ Roo.transpose(1, 2)).sum(0)
            del i_Q_1

            # 5
            Rph_1 = torch.sum(xo * (yv @ Rvo), axis = 2)
            Rph_2 = yv @ Rvo @ xo.T
            del Rvo
            Rph_1_L = Rph_1 @ L_KL
            del Rph_1
            Rph_2_L = Rph_2.transpose(1, 2) * L_KL
            del Rph_2
            Rl2 = 2.0 * (yv * Rph_1_L[:, :, None]).transpose(1, 2) @ xo - yv.T @ Rph_2_L @ xo
            del Rph_1_L, Rph_2_L
            rhs1_sri_r1 += (Rvv.transpose(1, 2) @ Rl2).sum(0)

            # 6
            rhs1_sri_r1 -= (Rl2 @ Roo.transpose(1, 2)).sum(0)
            del Rl2

            # 7&8 pre and 9&10 pre
            Tph_1_p = torch.sum(xo * (yv @ Tvo_p), axis = 2)
            Tph_2_p = yv @ Tvo_p @ xo.T
            Tph_1_L_p = Tph_1_p @ L_KL
            del Tph_1_p
            Tph_2_L_p = Tph_2_p.transpose(1, 2) * L_KL
            del Tph_2_p
            Tl2_exchange_p = yv.T @ Tph_2_L_p @ xo
            del Tph_2_L_p
            l2lt2_vv -= (Tl2_exchange_p @ Tvo_p.transpose(1, 2)).sum(0)
            l2lt2_oo -= (Tvo_p.transpose(1, 2) @ Tl2_exchange_p).sum(0)
            Tl2_p = 2.0 * (yv * Tph_1_L_p[:, :, None]).transpose(1, 2) @ xo - Tl2_exchange_p
            del Tph_1_L_p, Tl2_exchange_p
            Tph_1_m = torch.sum(xo * (yv @ Tvo_m), axis = 2)
            Tph_2_m = yv @ Tvo_m @ xo.T
            Tph_1_L_m = Tph_1_m @ L_KL
            del Tph_1_m
            Tph_2_L_m = Tph_2_m.transpose(1, 2) * L_KL
            del Tph_2_m
            Tl2_exchange_m = yv.T @ Tph_2_L_m @ xo
            del Tph_2_L_m
            l2lt2_vv += (Tl2_exchange_m @ Tvo_m.transpose(1, 2)).sum(0)
            l2lt2_oo += (Tvo_m.transpose(1, 2) @ Tl2_exchange_m).sum(0)
            Tl2_m = 2.0 * (yv * Tph_1_L_m[:, :, None]).transpose(1, 2) @ xo - Tl2_exchange_m
            del Tph_1_L_m, Tl2_exchange_m

            # 11
            RT_1_p = Rov @ Tvo_p
            RT_2_p = Rvv @ Tvo_p
            RTph_1_p = torch.sum(xo * (yv @ RT_2_p), axis = 2)
            RTph_2_p = yv @ RT_2_p @ xo.T
            del RT_2_p
            RTph_1_L_p = RTph_1_p @ L_KL
            del RTph_1_p
            RTph_2_L_p = RTph_2_p.transpose(1, 2) * L_KL
            del RTph_2_p
            Rl2T_1_p = 2.0 * (yv * RTph_1_L_p[:, :, None]).transpose(1, 2) @ xo - yv.T @ RTph_2_L_p @ xo
            del RTph_1_L_p, RTph_2_L_p
            rhs1_sri_r1 -= (Rl2T_1_p @ RT_1_p.transpose(1, 2)).sum(0)
            RT_1_m = Rov @ Tvo_m
            RT_2_m = Rvv @ Tvo_m
            RTph_1_m = torch.sum(xo * (yv @ RT_2_m), axis = 2)
            RTph_2_m = yv @ RT_2_m @ xo.T
            del RT_2_m
            RTph_1_L_m = RTph_1_m @ L_KL
            del RTph_1_m
            RTph_2_L_m = RTph_2_m.transpose(1, 2) * L_KL
            del RTph_2_m
            Rl2T_1_m = 2.0 * (yv * RTph_1_L_m[:, :, None]).transpose(1, 2) @ xo - yv.T @ RTph_2_L_m @ xo
            del RTph_1_L_m, RTph_2_L_m
            rhs1_sri_r1 += (Rl2T_1_m @ RT_1_m.transpose(1, 2)).sum(0)

            # 12
            TR_1_p = Tvo_p @ Rov
            TR_2_p = Tvo_p @ Roo
            TRph_1_p = torch.sum(xo * (yv @ TR_2_p), axis = 2)
            TRph_2_p = yv @ TR_2_p @ xo.T
            del TR_2_p
            TRph_1_L_p = TRph_1_p @ L_KL
            del TRph_1_p
            TRph_2_L_p = TRph_2_p.transpose(1, 2) * L_KL
            del TRph_2_p
            Rl2T_2_p = 2.0 * (yv * TRph_1_L_p[:, :, None]).transpose(1, 2) @ xo - yv.T @ TRph_2_L_p @ xo
            del TRph_1_L_p, TRph_2_L_p
            rhs1_sri_r1 += (TR_1_p.transpose(1, 2) @ Rl2T_2_p).sum(0)
            TR_1_m = Tvo_m @ Rov
            TR_2_m = Tvo_m @ Roo
            TRph_1_m = torch.sum(xo * (yv @ TR_2_m), axis = 2)
            TRph_2_m = yv @ TR_2_m @ xo.T
            del TR_2_m
            TRph_1_L_m = TRph_1_m @ L_KL
            del TRph_1_m
            TRph_2_L_m = TRph_2_m.transpose(1, 2) * L_KL
            del TRph_2_m
            Rl2T_2_m = 2.0 * (yv * TRph_1_L_m[:, :, None]).transpose(1, 2) @ xo - yv.T @ TRph_2_L_m @ xo
            del TRph_1_L_m, TRph_2_L_m
            rhs1_sri_r1 -= (TR_1_m.transpose(1, 2) @ Rl2T_2_m).sum(0)

            # 13-1
            iQ_2_p = torch.sum(Rov.transpose(1, 2) * Tvo_p, dim = (1, 2))
            rhs1_sri_r1 += (2.0 * iQ_2_p[:, None, None] * Rvv.transpose(1, 2) @ Tl2_p).sum(0)
            iQ_2_m = torch.sum(Rov.transpose(1, 2) * Tvo_m, dim = (1, 2))
            del Rov
            rhs1_sri_r1 -= (2.0 * iQ_2_m[:, None, None] * Rvv.transpose(1, 2) @ Tl2_m).sum(0)
            TRT_1_p = Tvo_p @ RT_1_p
            del Tvo_p
            TRTph_1_p = torch.sum(xo * (yv @ TRT_1_p), axis = 2)
            TRTph_2_p = yv @ TRT_1_p @ xo.T
            del TRT_1_p
            TRTph_1_L_p = TRTph_1_p @ L_KL
            del TRTph_1_p
            TRTph_2_L_p = TRTph_2_p.transpose(1, 2) * L_KL
            del TRTph_2_p
            Rl2t2_1_p = 2.0 * (yv * TRTph_1_L_p[:, :, None]).transpose(1, 2) @ xo - yv.T @ TRTph_2_L_p @ xo
            del TRTph_1_L_p, TRTph_2_L_p
            rhs1_sri_r1 -= (Rvv.transpose(1, 2) @ Rl2t2_1_p).sum(0)
            TRT_1_m = Tvo_m @ RT_1_m
            del Tvo_m
            TRTph_1_m = torch.sum(xo * (yv @ TRT_1_m), axis = 2)
            TRTph_2_m = yv @ TRT_1_m @ xo.T
            del TRT_1_m
            TRTph_1_L_m = TRTph_1_m @ L_KL
            del TRTph_1_m
            TRTph_2_L_m = TRTph_2_m.transpose(1, 2) * L_KL
            del TRTph_2_m
            Rl2t2_1_m = 2.0 * (yv * TRTph_1_L_m[:, :, None]).transpose(1, 2) @ xo - yv.T @ TRTph_2_L_m @ xo
            del TRTph_1_L_m, TRTph_2_L_m
            rhs1_sri_r1 += (Rvv.transpose(1, 2) @ Rl2t2_1_m).sum(0)

            # 13-2
            rhs1_sri_r1 += (- (Rvv @ TR_1_p).transpose(1, 2) @ Tl2_p + (Rvv @ TR_1_m).transpose(1, 2) @ Tl2_m).sum(0)
            del Rvv
            rhs1_sri_r1 += (- TR_1_p.transpose(1, 2) @ Rl2T_1_p + TR_1_m.transpose(1, 2) @ Rl2T_1_m).sum(0)
            del Rl2T_1_m, Rl2T_1_p, TR_1_m, TR_1_p

            # 14-1
            rhs1_sri_r1 -= (2.0 * iQ_2_p[:, None, None] * Tl2_p @ Roo.transpose(1, 2)).sum(0)
            del iQ_2_p
            rhs1_sri_r1 += (2.0 * iQ_2_m[:, None, None] * Tl2_m @ Roo.transpose(1, 2)).sum(0)
            del iQ_2_m
            rhs1_sri_r1 += (Rl2t2_1_p @ Roo.transpose(1, 2)).sum(0)
            del Rl2t2_1_p
            rhs1_sri_r1 -= (Rl2t2_1_m @ Roo.transpose(1, 2)).sum(0)
            del Rl2t2_1_m

            # 14-2
            rhs1_sri_r1 += (Tl2_p @ (RT_1_p @ Roo).transpose(1, 2) - Tl2_m @ (RT_1_m @ Roo).transpose(1, 2)).sum(0)
            del Roo, Tl2_m, Tl2_p
            rhs1_sri_r1 += (Rl2T_2_p @ RT_1_p.transpose(1, 2) - Rl2T_2_m @ RT_1_m.transpose(1, 2)).sum(0)
            del RT_1_m, RT_1_p, Rl2T_2_m, Rl2T_2_p

        rhs1_sri_r1 /= ntheta
        l2lt2_oo /= ntheta
        l2lt2_vv /= ntheta
        O = xo @ xo.T
        V = yv @ yv.T
        core = (T_KL @ (O * V)) @ L_KL.T
        l2lt2_oo += 2.0 * (xo.T @ (V * core) @ xo)
        l2lt2_vv += 2.0 * (yv.T @ (O * core.T) @ yv)
        del O, V, core

        ## rhs1_sri_r2 ##
        for _, _, Roo, Rov, Rvv in Prefetch((Roo_ph_a, Rov_ph_a, Rvv_ph_a), ntheta, xchunk):
            Roo, Rov, Rvv = [q.to(dtype2) for q in (Roo, Rov, Rvv)]

            # 7
            i_Q_1 = torch.sum(l2lt2_vv * Rvv, dim = (1, 2))
            rhs1_sri_r2 += (2.0 * i_Q_1[:, None, None] * Rov.transpose(1, 2) - Rvv.transpose(1, 2) @ l2lt2_vv @ Rov.transpose(1, 2)).sum(0)
            del Rvv, i_Q_1

            # 9
            i_Q_2 = torch.sum(l2lt2_oo * Roo, dim = (1, 2))
            rhs1_sri_r2 -= (2.0 * i_Q_2[:, None, None] * Rov.transpose(1, 2) - Rov.transpose(1, 2) @ l2lt2_oo @ Roo.transpose(1, 2)).sum(0)
            del Roo, Rov, i_Q_2

        rhs1_sri_r2 /= ntheta

        ## no direct sri ##

        # 1-1~3
        rhs1 += Fov_hat.T + Fvv_hat.T @ l1 - l1 @ Foo_hat.T

        # 2
        lph_3 = torch.sum(xo * (yv @ l1), axis = 1)
        lph_4 = yv @ l1 @ xo.T
        lph_3_T = lph_3 @ T_KL
        lph_4_T = lph_4.T * T_KL
        l1t2l = 2.0 * (yv * lph_3_T[:, None]).T @ xo - yv.T @ lph_4_T @ xo # (e, m)
        cph_1 = torch.sum(po * (hv @ l1t2l), axis = 1)
        cph_2 = hv @ l1t2l @ po.T
        cph_1_M = cph_1 @ M_KL
        cph_2_M = cph_2.T * M_KL
        rhs1 += 2.0 * (hv * cph_1_M[:, None]).T @ po - hv.T @ cph_2_M @ po

        # 3
        rhs1 -= l1 @ Foo_hat_add.T

        # 4
        rhs1 += Fvv_hat_add.T @ l1

        # 8
        rhs1 -= l2lt2_vv @ Fov_hat.T

        # 10
        rhs1 -= Fov_hat.T @ l2lt2_oo

        # sum up
        rhs1 += rhs1_sri_r1 + rhs1_sri_r2

        return (l1 + rhs1 / Dai).to(dtype), l2lt2_oo, l2lt2_vv


    compiled_l2 = {}

    # per-chunk Lambda doubles residual (pure function of its tensor args)
    def chunk_body_l2(Lt_KL_pre, xo, yv, W3, W4, WWL, L_KL, l1,
                      Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p):
        # 1-3
        Rl_1 = Rvv.transpose(1, 2) @ l1
        uuR_1 = torch.sum(xo * (yv @ Rov.transpose(1, 2)), axis = 2)
        uuRl_1 = torch.sum(xo * (yv @ Rl_1), axis = 2)
        del Rl_1
        Lt_KL_pre += uuRl_1.T @ uuR_1
        del uuRl_1

        # 1-4
        Rl_2 = l1 @ Roo.transpose(1, 2)
        uuRl_2 = torch.sum(xo * (yv @ Rl_2), axis = 2)
        del Rl_2
        Lt_KL_pre -= uuRl_2.T @ uuR_1
        del uuRl_2

        # 2-3
        uhR_1 = yv @ Rvv.transpose(1, 2) @ yv.T
        del Rvv
        WW_5 = W3 * uhR_1
        Lt_KL_pre += (0.5 * (WW_5 @ L_KL @ WW_5.transpose(1, 2))).sum(0)

        # 2-4
        upR_1 = xo @ Roo @ xo.T
        del Roo
        WW_6 = upR_1 * W4
        Lt_KL_pre += (0.5 * (WW_6 @ L_KL @ WW_6.transpose(1, 2))).sum(0)

        # 3-1
        Rph_1 = torch.sum(xo * (yv @ Rvo), axis = 2)
        Rph_2 = yv @ Rvo @ xo.T
        del Rvo
        Rph_1_L = Rph_1 @ L_KL
        del Rph_1
        Rph_2_L = Rph_2.transpose(1, 2) * L_KL
        del Rph_2
        Rl2 = 2.0 * (yv * Rph_1_L[:, :, None]).transpose(1, 2) @ xo - yv.T @ Rph_2_L @ xo
        del Rph_1_L, Rph_2_L
        uuRl2 = torch.sum(xo * (yv @ Rl2), axis = 2)
        del Rl2
        Lt_KL_pre += uuRl2.T @ uuR_1
        del uuRl2

        # 3-2
        WW_7 = upR_1 * uhR_1
        del uhR_1, upR_1
        Lt_KL_pre -= (WWL @ WW_7.transpose(1, 2) + WW_5 @ L_KL @ WW_6.transpose(1, 2)).sum(0)
        del WW_5, WW_6, WW_7

        # 4
        TR_1_p = Tvo_p @ Rov
        uTRh_1_p = yv @ TR_1_p.transpose(1, 2) @ yv.T
        WW_8_p = W3 * uTRh_1_p
        del uTRh_1_p
        Lt_KL_pre += (0.5 * (WW_8_p @ L_KL @ WW_8_p.transpose(1, 2))).sum(0)
        del WW_8_p
        TR_1_m = Tvo_m @ Rov
        uTRh_1_m = yv @ TR_1_m.transpose(1, 2) @ yv.T
        WW_8_m = W3 * uTRh_1_m
        del uTRh_1_m
        Lt_KL_pre -= (0.5 * (WW_8_m @ L_KL @ WW_8_m.transpose(1, 2))).sum(0)
        del WW_8_m

        # 5
        RT_1_p = Rov @ Tvo_p
        uRTp_1_p = xo @ RT_1_p @ xo.T
        WW_9_p = uRTp_1_p * W4
        del uRTp_1_p
        Lt_KL_pre += (0.5 * (WW_9_p @ L_KL @ WW_9_p.transpose(1, 2))).sum(0)
        del WW_9_p
        RT_1_m = Rov @ Tvo_m
        uRTp_1_m = xo @ RT_1_m @ xo.T
        WW_9_m = uRTp_1_m * W4
        del uRTp_1_m
        Lt_KL_pre -= (0.5 * (WW_9_m @ L_KL @ WW_9_m.transpose(1, 2))).sum(0)
        del WW_9_m

        # Direct feedback: contract the complete T and Lambda cores.
        T_direct = uuR_1 @ T_KL.T
        T_exchange = (xo.T @ ((yv @ Rov.transpose(1, 2) @ xo.T) * T_KL)) @ yv
        feedback = 2.0 * (yv.T @ (T_direct[:, :, None] * xo)) - T_exchange.transpose(1, 2)
        del T_direct, T_exchange
        feedback_projected = (xo * (yv @ feedback)).sum(2)
        feedback_exchange = (xo.T @ ((yv @ feedback @ xo.T) * L_KL)) @ yv
        del feedback
        feedback_exchange = (xo * (yv @ feedback_exchange.transpose(1, 2))).sum(2)
        Lt_KL_pre += (2.0 * (feedback_projected @ WWL.T) - feedback_exchange).T @ uuR_1
        del feedback_projected, feedback_exchange, uuR_1

        # 10
        RTR_1_p = RT_1_p @ Rov
        phT_1_p = torch.sum(xo * (yv @ Tvo_p), axis = 2)
        tmp1_p = phT_1_p @ WWL.T
        del phT_1_p
        uuRTR_1_p = torch.sum(xo * (yv @ RTR_1_p.transpose(1, 2)), axis = 2)
        del RTR_1_p
        Lt_KL_pre -= 2.0 * (tmp1_p.T @ uuRTR_1_p)
        del tmp1_p

        upRT_1_p = xo @ RT_1_p @ xo.T
        del RT_1_p
        uhTR_1_p = yv @ TR_1_p.transpose(1, 2) @ yv.T
        del TR_1_p
        Lt_KL_pre += (WWL @ (upRT_1_p * uhTR_1_p).transpose(1, 2)).sum(0)

        RTR_1_m = RT_1_m @ Rov
        del Rov
        phT_1_m = torch.sum(xo * (yv @ Tvo_m), axis = 2)
        tmp1_m = phT_1_m @ WWL.T
        del phT_1_m
        uuRTR_1_m = torch.sum(xo * (yv @ RTR_1_m.transpose(1, 2)), axis = 2)
        del RTR_1_m
        Lt_KL_pre += 2.0 * (tmp1_m.T @ uuRTR_1_m)
        del tmp1_m

        upRT_1_m = xo @ RT_1_m @ xo.T
        del RT_1_m
        uhTR_1_m = yv @ TR_1_m.transpose(1, 2) @ yv.T
        del TR_1_m
        Lt_KL_pre -= (WWL @ (upRT_1_m * uhTR_1_m).transpose(1, 2)).sum(0)

        # 11-1
        phT_2_p = yv @ Tvo_p @ xo.T
        del Tvo_p
        RTl2_p = xo.T @ (phT_2_p * L_KL) @ yv
        del phT_2_p
        tmp3_p = torch.sum(xo * (yv @ RTl2_p.transpose(1, 2)), axis = 2)
        del RTl2_p
        Lt_KL_pre += tmp3_p.T @ uuRTR_1_p
        del tmp3_p, uuRTR_1_p

        phT_2_m = yv @ Tvo_m @ xo.T
        del Tvo_m
        RTl2_m = xo.T @ (phT_2_m * L_KL) @ yv
        del phT_2_m
        tmp3_m = torch.sum(xo * (yv @ RTl2_m.transpose(1, 2)), axis = 2)
        del RTl2_m
        Lt_KL_pre -= tmp3_m.T @ uuRTR_1_m
        del tmp3_m, uuRTR_1_m

        # 11-2
        Lt_KL_pre += (W3 * uhTR_1_p @ L_KL @ (W4 * upRT_1_p).transpose(1, 2)).sum(0)
        del uhTR_1_p, upRT_1_p

        Lt_KL_pre -= (W3 * uhTR_1_m @ L_KL @ (W4 * upRT_1_m).transpose(1, 2)).sum(0)
        del uhTR_1_m, upRT_1_m
        return Lt_KL_pre

    def update_l2(l1, L_KL, Foo_hat_add, Fvv_hat_add, l2lt2_oo, l2lt2_vv, dtype2):
        l1 = l1.to(dtype2)

        do_compile_l2 = inp.use_compile and device.type == 'cuda' and n_amp >= inp.compile_min_ninterp
        if do_compile_l2 and 'l2' not in compiled_l2:
            try:
                compiled_l2['l2'] = torch.compile(chunk_body_l2)
            except Exception as e:
                print(" update_l2: torch.compile unavailable (%s), keeping eager" % e, flush = True)
                compiled_l2['l2'] = chunk_body_l2
        chunk_f_l2 = compiled_l2['l2'] if do_compile_l2 else chunk_body_l2

        ### l2 contributions ###
        Lt_KL_pre = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        W3 = xo @ xo.T
        W4 = yv @ yv.T
        WW = W3 * W4
        WWL = WW @ L_KL
        O_lam = (xo @ po.T) * (yv @ hv.T)

        ## with sri ##
        for _, _, Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p in Prefetch((Roo_ph_a, Rov_ph_a, Rvo_ph_a, Rvv_ph_a, Rvo_TKL_minus_a, Rvo_TKL_plus_a), ntheta, xchunk):
            Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p = [q.to(dtype2) for q in (Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p)]
            Lt_KL_pre = chunk_f_l2(Lt_KL_pre, xo, yv, W3, W4, WWL, L_KL, l1, Roo, Rov, Rvo, Rvv, Tvo_m, Tvo_p)
        Lt_KL_pre /= ntheta

        ## without sri ##

        # 1-1
        Lt_KL_pre += 0.5 * (O_lam @ M_KL @ O_lam.T)

        # 1-2
        uut = torch.sum(xo * (yv @ l1), axis = 1)
        uuf = torch.sum(xo * (yv @ Fov_hat.T), axis = 1)
        Lt_KL_pre += torch.outer(uut, uuf)

        # 2-1
        hf_1 = yv @ Fvv_hat
        W4_2 = yv @ hf_1.T
        WW_2 = W3 * W4_2
        Lt_KL_pre += WW_2 @ WWL.T

        # 2-2
        pf_1 = xo @ Foo_hat.T
        W3_2 = xo @ pf_1.T
        WW_3 = W3_2 * W4
        Lt_KL_pre -= WW_3 @ WWL.T

        # 6
        WW_10 = (xo @ po.T) * (yv @ l2lt2_vv @ hv.T)
        Lt_KL_pre -= WW_10 @ M_KL @ O_lam.T

        # 7
        ucu_2 = yv @ Fvv_hat_add.T @ yv.T
        WW_11 = W3 * ucu_2
        Lt_KL_pre += WW_11 @ WWL.T

        # 8
        WW_12 = (yv @ hv.T) * (xo @ l2lt2_oo.T @ po.T)
        Lt_KL_pre -= WW_12 @ M_KL @ O_lam.T

        # 9
        ucu_4 = xo @ Foo_hat_add @ xo.T
        WW_13 = W4 * ucu_4
        Lt_KL_pre -= WW_13 @ WWL.T

        # The contracted terms are one-sided; add the pair transpose before solving.
        projected = sylvester_vectors.T @ (Lt_KL_pre + Lt_KL_pre.T) @ sylvester_vectors
        return L_KL + sylvester_vectors @ solve_sylvester(projected, sylvester_gaps) @ sylvester_vectors.T


    # ---- THC-sRI-CCSD lagrangian multiplier iterations ----
    t_ = time.time()

    l1 = t1.clone()
    L_KL = T_KL.clone()

    l_all = torch.empty((0, nvir * nocc), dtype = dtype, device = device)
    e_all = torch.empty((0, nvir * nocc), dtype = dtype, device = device)

    converged = False

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    print("\n starting THC-sRI-CCSD lagrangian multiplier iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
    title = "  iter    L1 rms        L2 rms  "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    for i in range(1, maxiter + 1):
        diis_active = flag_diis and 4 <= i <= maxiter
        l1_old = l1.clone()

        l1, l2lt2_oo, l2lt2_vv = update_l1(l1, L_KL, Foo_hat_add, Fvv_hat_add, dtype2)
        L_KL_new = update_l2(l1, L_KL, Foo_hat_add, Fvv_hat_add, l2lt2_oo, l2lt2_vv, dtype2)

        if flag_diis:
            if i == 4:
                print("  start DIIS", flush = True)
            if diis_active:
                l_all = torch.cat([l_all, l1.reshape(1, -1)], dim = 0)
                e_all = torch.cat([e_all, (l1 - l1_old).reshape(1, -1)], dim = 0)
                l_all, e_all, l_new = diis_cal(l_all, e_all, diis_max_count, dtype, device, dtype2)
                l1_new = l_new.reshape(nvir, nocc)
                l1 = diis_factor * l1 + (1.0 - diis_factor) * l1_new
                del l_new, l1_new

        dL_KL = torch.sqrt(torch.mean((L_KL_new - L_KL) ** 2))
        L_KL = L_KL_new
        dl1 = torch.sqrt(torch.mean((l1 - l1_old) ** 2))
        del l1_old
        print("%4d  %12.4e  %12.4e" %(i, dl1.item(), dL_KL.item()), flush = True)
        if abs(dl1) < r_convergence and dL_KL < r_convergence * 100:
            converged = True
            break

    print(separator, flush = True)

    if converged:
        print(" THC-sRI-CCSD lagrangian multiplier equations converged in", i, "iterations!", flush = True)
    else:
        print(" THC-sRI-CCSD lagrangian multiplier equations failed to converge within", maxiter, "iterations!", flush = True)
    print(" THC-sRI-CCSD lagrangian multiplier equation time:    %.6f s" % (time.time() - t_), flush = True)

    print("", flush = True)
    print_amplitudes_t1(l1, name = "L")
    if m_print:
        print("\n l1:\n", l1.cpu().numpy(), flush = True)

    # ---- outputs (dataclass) ----
    out = replace(out,
        l1 = l1,
        L_KL = L_KL,
    )
    # ---- workspace for the gradient ----
    state = dict(
        mf = mf, nocc = nocc, nvir = nvir, nmo = nmo, o = o, v = v, ncore = ncore,
        C = C, Cocc = Cocc, Dai = Dai, eo = eo, ev = ev,
        ntheta = ntheta, seed_index = seed_index,
        t1 = t1, T_KL = T_KL,
        l1 = l1, L_KL = L_KL, xo = xo, yv = yv,
        l2lt2_oo = l2lt2_oo, l2lt2_vv = l2lt2_vv,
        Rvo_TKL_minus_a = Rvo_TKL_minus_a, Rvo_TKL_plus_a = Rvo_TKL_plus_a,
        xchunk = xchunk,
    )
    return out, state


# =====================================================================
# Z-vector equation and gradient solution
# =====================================================================

def solve_ground_state_grad(inp, out, state):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
    m_print = inp.m_print

    # unpack the workspace
    mf = state['mf']
    nocc = state['nocc']
    nvir = state['nvir']
    nmo = state['nmo']
    o = state['o']
    v = state['v']
    C = state['C']
    Cocc = state['Cocc']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    ntheta = state['ntheta']
    seed_index = state['seed_index']
    t1 = state['t1']
    T_KL = state['T_KL']
    l1 = state['l1']
    L_KL = state['L_KL']
    l2lt2_oo = state['l2lt2_oo']
    l2lt2_vv = state['l2lt2_vv']
    xo = state['xo']
    yv = state['yv']
    Rvo_TKL_minus_a = state['Rvo_TKL_minus_a']
    Rvo_TKL_plus_a = state['Rvo_TKL_plus_a']
    xchunk = state['xchunk']

    mol = mf.mol
    if state['ncore']:
        raise NotImplementedError("The gradient requires all occupied orbitals correlated; set auto_frozen_core = False")
    if mol.spin != 0 or not np.all(np.isin(mf.mo_occ, [0, 2])):
        raise ValueError("Gradient requires a closed-shell RHF reference")
    norb = mol.nao_nr()

    state.clear()

    def make_gradient_rdm(t1, T_KL, l1, L_KL, l2lt2_oo, l2lt2_vv, dtype2):
        t1 = t1.to(dtype2)
        l1 = l1.to(dtype2)

        # OPDM
        t1l1_oo = t1.T @ l1
        t1l1_vv = t1 @ l1.T
        dm1mo = torch.zeros((nmo, nmo), dtype = dtype, device = device)
        doo = - t1l1_oo.T - l2lt2_oo
        dvv = t1l1_vv + l2lt2_vv
        dm1mo[o, o] = doo + doo.T
        dm1mo[v, v] = dvv + dvv.T
        del doo, dvv

        # contract density factors directly with the deterministic RI tensor
        B_d2 = ntheta_zeros((naux, nmo, nmo), dtype, device, inp.cpu_offload)
        density_paths = {}
        identity = (0, 1, 2, 3)
        sym_perms = (identity, (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2))

        def compose_perm(p, q):
            return tuple(p[q[i]] for i in range(4))

        def density_variants(raw_axes, d2_terms, placements):
            variants = []
            for p, c2 in d2_terms:
                for q, cq in placements:
                    for sym_perm in sym_perms:
                        perm = compose_perm(compose_perm(p, q), sym_perm)
                        axes = ''.join(raw_axes[i] for i in perm)
                        variants.append((axes, perm, 0.25 * c2 * cq))
            return variants

        density_map = {
            'goooo': density_variants('oooo', ((identity, 1.0), ((2, 1, 0, 3), -0.5)), ((identity, 2.0), ((1, 0, 3, 2), 2.0))),
            'gvvvv': density_variants('vvvv', ((identity, 1.0), ((0, 3, 2, 1), -0.5)), ((identity, 2.0), ((1, 0, 3, 2), 2.0))),
            'gooov': density_variants('ooov', ((identity, 2.0), ((2, 1, 0, 3), -1.0)), ((identity, 1.0), ((2, 3, 0, 1), 1.0), ((1, 0, 3, 2), 1.0), ((3, 2, 1, 0), 1.0))),
            'govvv': density_variants('ovvv', ((identity, 2.0), ((0, 3, 2, 1), -1.0)), ((identity, 1.0), ((2, 3, 0, 1), 1.0), ((1, 0, 3, 2), 1.0), ((3, 2, 1, 0), 1.0))),
            'govov': density_variants('ovov', ((identity, 2.0), ((2, 1, 0, 3), -1.0)), ((identity, 1.0), ((2, 3, 0, 1), 1.0), ((1, 0, 3, 2), 1.0), ((3, 2, 1, 0), 1.0))),
            'doovv': density_variants('oovv', ((identity, 1.0),), ((identity, 1.0), ((1, 0, 3, 2), 1.0), ((2, 3, 0, 1), 1.0), ((3, 2, 1, 0), 1.0))),
            'dovvo': density_variants('ovvo', ((identity, 1.0),), ((identity, 1.0), ((3, 2, 1, 0), 1.0), ((1, 0, 3, 2), 1.0), ((2, 3, 0, 1), 1.0)))
        }

        def add_g(name, coefficient, equation, A, B):
            key = (name, equation)
            if key not in density_paths:
                left, right, labels = equation.replace(' ', '').replace('->', ',').split(',')
                variants = {}
                for axes, perm, factor in density_map[name]:
                    output_labels = labels[perm[0]] + labels[perm[1]]
                    r_labels = labels[perm[2]] + labels[perm[3]]
                    if r_labels[0] > r_labels[1]:
                        r_labels = r_labels[::-1]
                        axes = axes[:2] + axes[3] + axes[2]
                    variant = (axes, output_labels, r_labels)
                    variants[variant] = variants.get(variant, 0.0) + factor
                paths = []
                for (axes, output_labels, r_labels), factor in variants.items():
                    if factor == 0:
                        continue
                    left_shared = set(r_labels) & set(left)
                    right_shared = set(r_labels) & set(right)
                    swap = len(right_shared) > len(left_shared)
                    first_labels, second_labels = (right, left) if swap else (left, right)
                    shared = right_shared if swap else left_shared
                    intermediate_labels = ''.join(label for label in r_labels + first_labels if label not in shared)
                    equation1 = f'Q{r_labels}, {first_labels}->Q{intermediate_labels}'
                    equation2 = f'Q{intermediate_labels}, {second_labels}->Q{output_labels}'
                    selections = tuple(o if axis == 'o' else v for axis in axes)
                    paths.append((selections, factor, swap, equation1, equation2))
                density_paths[key] = paths
            if 'x' in equation:
                # bound the (Q, x, ...) intermediate to ~200 MB (aux_block // xchunk collapsed to 1 for small xchunk)
                density_aux_block = min(aux_block, int(2.0e8 / max(1.0, xchunk * nmo * nmo * 8)))
            else:
                density_aux_block = aux_block
            for s, e, B_Q in Prefetch((B_Q_pq,), naux, density_aux_block):
                B_Q = B_Q.to(dtype2)
                for (psel, qsel, rsel, ssel), factor, swap, equation1, equation2 in density_paths[key]:
                    first, second = (B, A) if swap else (A, B)
                    intermediate = torch.einsum(equation1, B_Q[:, rsel, ssel], first)
                    piece = torch.einsum(equation2, intermediate, second)
                    del intermediate
                    target = B_d2.data[s:e, psel, qsel] if isinstance(B_d2, NthetaBuffer) else B_d2[s:e, psel, qsel]
                    if isinstance(B_d2, NthetaBuffer):
                        target.add_(piece.detach().to(device = 'cpu', dtype = dtype), alpha = coefficient * factor)
                    else:
                        target.add_(piece, alpha = coefficient * factor)
                    del piece, target
                del B_Q

        # sample-independent contractions
        hv_t1 = yv @ t1
        po_t1 = xo @ t1.T
        po_po = xo @ xo.T
        add_g('gooov', -1.0, 'ak, ij->ijka', t1, l2lt2_oo)
        add_g('govvv', 1.0, 'ai, bc->iabc', t1, l2lt2_vv)
        t1_l2t2_oo = t1 @ l2lt2_oo.T
        add_g('govov', -1.0, 'ai, bj->iajb', t1, t1_l2t2_oo)
        del t1_l2t2_oo
        l2t2_vv_t1 = l2lt2_vv.T @ t1
        add_g('govov', -1.0, 'ai, bj->iajb', t1, l2t2_vv_t1)
        del l2t2_vv_t1
        add_g('gooov', -1.0, 'ak, ij->ijka', t1, t1l1_oo)
        add_g('govvv', 1.0, 'ai, bc->iabc', t1, t1l1_vv.T)
        add_g('dovvo', (2.0), 'bj, ai->iabj', t1, l1)
        add_g('doovv', -1.0, 'bi, aj->ijab', t1, l1)
        add_g('govov', (0.5), 'ai, bj->iajb', t1, t1)
        l1_ph = yv @ l1
        l1_diag = (l1_ph * xo).sum(dim = 1)
        del l1_ph
        T_l1_diag = T_KL @ l1_diag
        del l1_diag
        T_l1_direct = (yv * T_l1_diag[:, None]).T @ xo
        del T_l1_diag
        add_g('govov', (2.0), 'bj, ai->iajb', t1, T_l1_direct)
        del T_l1_direct
        l1_hp = xo @ l1.T @ yv.T
        T_l1_exchange = ((l1_hp * T_KL).T @ yv).T @ xo
        del l1_hp
        add_g('govov', -1.0, 'bj, ai->iajb', t1, T_l1_exchange)
        del T_l1_exchange
        t1l1_t1 = t1l1_vv @ t1
        add_g('govov', -1.0, 'ai, bj->iajb', t1, t1l1_t1)
        del t1l1_t1

        # independent streams: T_KL uses seed_2; T_KL copy uses seed_1; L uses seed_3
        seed_1, _, seed_3 = seed_bank(seed_index)
        Rvo_LKL_minus_a, Rvo_LKL_plus_a = dec_T(L_KL, xo, yv, seed_3, truncate = False)
        Rvo_TKL2_minus_a, Rvo_TKL2_plus_a = dec_T(T_KL, xo, yv, seed_1)

        for _, _, Lp, Lm, Rp, Rm, Rp2, Rm2 in Prefetch((Rvo_LKL_plus_a, Rvo_LKL_minus_a, Rvo_TKL_plus_a, Rvo_TKL_minus_a, Rvo_TKL2_plus_a, Rvo_TKL2_minus_a), ntheta, xchunk):
            Lp, Lm, Rp, Rm, Rp2, Rm2 = [q.to(dtype2) for q in (Lp, Lm, Rp, Rm, Rp2, Rm2)]
            for sign_y, Yvo in ((1.0, Lp), (-1.0, Lm)):
                weight_y = sign_y / ntheta
                t1Y_oo = t1.T @ Yvo
                t1Y_vv = t1 @ Yvo.transpose(1, 2)
                t1Yt1 = t1Y_vv @ t1
                Y_ph = yv @ Yvo
                Y_diag = (Y_ph * xo).sum(dim = 2)
                del Y_ph
                TY_diag = Y_diag @ T_KL.T
                del Y_diag
                TY_direct = (yv * TY_diag[:, :, None]).transpose(1, 2) @ xo
                del TY_diag
                Y_hp = xo @ Yvo.transpose(1, 2) @ yv.T
                TY_exchange = ((Y_hp * T_KL).transpose(1, 2) @ yv).transpose(1, 2) @ xo
                del Y_hp

                # L samples with THC T_KL contractions
                add_g('goooo', weight_y, 'xij, xkl->ijkl', t1Y_oo, t1Y_oo)
                add_g('gvvvv', weight_y, 'xab, xcd->abcd', t1Y_vv.transpose(1, 2), t1Y_vv.transpose(1, 2))
                add_g('gooov', - weight_y, 'xij, xak->ijka', t1Y_oo.transpose(1, 2), Yvo)
                add_g('gooov', -(2.0 * weight_y), 'xij, xak->ijka', t1Y_oo, TY_direct)
                add_g('gooov', weight_y, 'xij, xak->ijka', t1Y_oo, TY_exchange)
                add_g('gooov', weight_y, 'xak, xij->ijka', t1Yt1, t1Y_oo)
                add_g('govvv', weight_y, 'xbc, xai->iabc', t1Y_vv, Yvo)
                add_g('govvv', - weight_y, 'xai, xbc->iabc', t1Yt1, t1Y_vv.transpose(1, 2))
                add_g('govvv', 2.0 * weight_y, 'xbc, xai->iabc', t1Y_vv.transpose(1, 2), TY_direct)
                add_g('govvv', - weight_y, 'xbc, xai->iabc', t1Y_vv.transpose(1, 2), TY_exchange)
                add_g('dovvo', 4.0 * weight_y, 'xbj, xai->iabj', TY_direct, Yvo)
                add_g('dovvo', -(2.0 * weight_y), 'xbj, xai->iabj', TY_exchange, Yvo)
                add_g('dovvo', -(2.0 * weight_y), 'xbj, xai->iabj', t1Yt1, Yvo)
                add_g('dovvo', weight_y, 'xab, xij->iabj', t1Y_vv.transpose(1, 2), t1Y_oo.transpose(1, 2))
                add_g('doovv', -(2.0 * weight_y), 'xbi, xaj->ijab', TY_direct, Yvo)
                add_g('doovv', weight_y, 'xbi, xaj->ijab', TY_exchange, Yvo)
                add_g('doovv', -(2.0 * weight_y), 'xab, xij->ijab', t1Y_vv.transpose(1, 2), t1Y_oo)
                add_g('doovv', weight_y, 'xbi, xaj->ijab', t1Yt1, Yvo)
                add_g('govov', 0.5 * weight_y, 'xai, xbj->iajb', Yvo, Yvo)
                add_g('govov', 0.5 * weight_y, 'xai, xbj->iajb', t1Yt1, t1Yt1)
                add_g('govov', - weight_y, 'xai, xbj->iajb', TY_direct, TY_exchange)
                add_g('govov', 0.5 * weight_y, 'xai, xbj->iajb', TY_exchange, TY_exchange)
                add_g('govov', 2.0 * weight_y, 'xai, xbj->iajb', TY_direct, TY_direct)
                add_g('govov', - weight_y, 'xai, xbj->iajb', TY_exchange, TY_direct)
                add_g('govov', -(2.0 * weight_y), 'xbj, xai->iajb', t1Yt1, TY_direct)
                add_g('govov', weight_y, 'xbj, xai->iajb', t1Yt1, TY_exchange)
                del t1Yt1, TY_direct, TY_exchange

                # reuse each X/Y pair across all density blocks
                for sign_x, Xvo in ((1.0, Rp), (-1.0, Rm)):
                    weight_xy = sign_x * sign_y / ntheta
                    XY_oo = Xvo.transpose(1, 2) @ Yvo
                    YX_vv = Yvo @ Xvo.transpose(1, 2)
                    Xt1Y = Xvo @ t1Y_oo.transpose(1, 2)
                    t1YX = t1Y_vv @ Xvo
                    add_g('goooo', weight_xy, 'xij, xkl->ijkl', XY_oo, XY_oo)
                    add_g('gvvvv', weight_xy, 'xab, xcd->abcd', YX_vv, YX_vv)
                    add_g('gooov', weight_xy, 'xak, xij->ijka', Xt1Y, XY_oo)
                    add_g('gooov', weight_xy, 'xak, xij->ijka', t1YX, XY_oo)
                    add_g('govvv', - weight_xy, 'xai, xbc->iabc', Xt1Y, YX_vv)
                    add_g('govvv', - weight_xy, 'xai, xbc->iabc', t1YX, YX_vv)
                    add_g('dovvo', weight_xy, 'xab, xij->iabj', YX_vv, XY_oo.transpose(1, 2))
                    add_g('doovv', -(2.0 * weight_xy), 'xab, xij->ijab', YX_vv, XY_oo)
                    add_g('govov', 0.5 * weight_xy, 'xai, xbj->iajb', t1YX, t1YX)
                    add_g('govov', 0.5 * weight_xy, 'xai, xbj->iajb', Xt1Y, Xt1Y)
                    add_g('govov', weight_xy, 'xai, xbj->iajb', t1YX, Xt1Y)
                    del Xt1Y, t1YX

                    # the second T_KL sample remains independent
                    for sign_x1, Xvo1 in ((1.0, Rp2), (-1.0, Rm2)):
                        weight_xxy = weight_xy * sign_x1
                        XYX = YX_vv.transpose(1, 2) @ Xvo1
                        X1XY = Xvo1 @ XY_oo.transpose(1, 2)
                        add_g('govov', 0.5 * weight_xxy, 'xai, xbj->iajb', XYX, XYX)
                        add_g('govov', 0.5 * weight_xxy, 'xai, xbj->iajb', XYX, X1XY)
                        del XYX, X1XY
                    del Xvo1, XY_oo, YX_vv
                del Xvo, t1Y_oo, t1Y_vv
            del Yvo

            # T_KL samples with THC L contractions
            for sign_x, Xvo in ((1.0, Rp), (-1.0, Rm)):
                weight_x = sign_x / ntheta
                Xl1_oo = Xvo.transpose(1, 2) @ l1
                add_g('gooov', - weight_x, 'xak, xij->ijka', Xvo, Xl1_oo)
                del Xl1_oo
                l1X_vv = l1 @ Xvo.transpose(1, 2)
                add_g('govvv', weight_x, 'xai, xbc->iabc', Xvo, l1X_vv)
                del l1X_vv
                X_ph = yv @ (xo @ Xvo.transpose(1, 2)).transpose(1, 2)
                XL_ph = X_ph * L_KL
                XL_hp = X_ph.transpose(1, 2) * L_KL
                del X_ph
                XLt1_oo = (XL_ph @ hv_t1).transpose(1, 2) @ xo
                add_g('gooov', weight_x, 'xij, xak->ijka', XLt1_oo, Xvo)
                del XLt1_oo
                XLt1_vv = yv.T @ (XL_hp @ po_t1)
                add_g('govvv', - weight_x, 'xbc, xai->iabc', XLt1_vv, Xvo)
                del XLt1_vv
                LX_exchange = yv.T @ (XL_hp @ xo)
                add_g('dovvo', -(2.0 * weight_x), 'xbj, xai->iabj', Xvo, LX_exchange)
                add_g('doovv', weight_x, 'xbi, xaj->ijab', Xvo, LX_exchange)
                del LX_exchange
                add_g('govov', 0.5 * weight_x, 'xai, xbj->iajb', Xvo, Xvo)
                Xt1l1 = Xvo @ t1l1_oo.T
                add_g('govov', - weight_x, 'xbj, xai->iajb', Xt1l1, Xvo)
                del Xt1l1
                t1l1X = t1l1_vv @ Xvo
                add_g('govov', - weight_x, 'xbj, xai->iajb', t1l1X, Xvo)
                del t1l1X
                LX_cross = (XL_ph @ yv).transpose(1, 2) @ xo
                LX_hp = xo @ (yv @ LX_cross).transpose(1, 2)
                TLX_exchange = yv.T @ (LX_hp * T_KL @ xo)
                del LX_hp
                add_g('govov', 0.5 * weight_x, 'xai, xbj->iajb', Xvo, TLX_exchange)
                del TLX_exchange
                LX_diag = ((xo @ LX_cross.transpose(1, 2)) * yv).sum(dim = 2)
                del LX_cross
                TLX_diag = LX_diag @ T_KL.T
                del LX_diag
                TLX_direct = yv.T @ (xo * TLX_diag[:, :, None])
                del TLX_diag
                add_g('govov', - weight_x, 'xai, xbj->iajb', Xvo, TLX_direct)
                del TLX_direct
                t1XLt1 = (XL_ph.transpose(1, 2) @ po_t1).transpose(1, 2) @ yv @ t1
                add_g('govov', weight_x, 'xbj, xai->iajb', t1XLt1, Xvo)
                del t1XLt1, XL_ph, XL_hp
            del Xvo

            # independent T_KL sample and the refreshed Lambda matrices
            for sign_x1, Xvo1 in ((1.0, Rp2), (-1.0, Rm2)):
                weight_x1 = sign_x1 / ntheta
                X1L_ph = yv @ (xo @ Xvo1.transpose(1, 2)).transpose(1, 2) * L_KL
                X1L_vv = po_po @ X1L_ph @ yv @ yv.T
                del X1L_ph
                TX1L = ((X1L_vv * T_KL).transpose(1, 2) @ yv).transpose(1, 2) @ xo
                del X1L_vv
                add_g('govov', 0.5 * weight_x1, 'xai, xbj->iajb', TX1L, Xvo1)
                del TX1L
                X1_l2t2_oo = Xvo1 @ l2lt2_oo.T
                add_g('govov', - weight_x1, 'xai, xbj->iajb', Xvo1, X1_l2t2_oo)
                del X1_l2t2_oo
                l2t2_vv_X1 = l2lt2_vv.T @ Xvo1
                add_g('govov', - weight_x1, 'xai, xbj->iajb', Xvo1, l2t2_vv_X1)
                del l2t2_vv_X1
            del Xvo1
            del Lp, Lm, Rp, Rm, Rp2, Rm2
        del Rvo_LKL_minus_a, Rvo_LKL_plus_a, Rvo_TKL2_minus_a, Rvo_TKL2_plus_a
        del t1l1_oo, t1l1_vv, hv_t1, po_t1, po_po

        return dm1mo, B_d2

    # ---- THC-sRI-CCSD z-vector iterations ----
    t_ = time.time()

    C, Cocc, Dai, eo, ev = [q.to(dtype) for q in (C, Cocc, Dai, eo, ev)]

    # B_Q_pq
    auxmol = df.addons.make_auxmol(mol, auxbasis = inp.aux_basis)
    naux = auxmol.nao_nr()
    aux_block = inp.aux_block
    A_ab_np = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e', aosym = 's1')
    A_ab = torch.tensor(A_ab_np.transpose(2, 0, 1), dtype = dtype, device = device)
    del A_ab_np
    V = torch.tensor(auxmol.intor('int2c2e'), dtype = dtype, device = device)
    Ve, Vu = torch.linalg.eigh(V)
    if torch.any(Ve <= 0).item():
        raise RuntimeError("The auxiliary metric must be positive definite")
    V_inv_half = (Vu * (Ve ** -0.5)) @ Vu.T
    del V, Ve, Vu

    B_Q_pq = ntheta_empty((naux, nmo, nmo), dtype, device, inp.cpu_offload)
    for s in range(0, naux, aux_block):
        e = min(s + aux_block, naux)
        B_Q_ab = (V_inv_half[s:e] @ A_ab.reshape(A_ab.shape[0], -1)).reshape(-1, norb, norb)
        B_Q_pq[s:e] = (C.T @ B_Q_ab) @ C
        del B_Q_ab

    # calculate B_d2
    t_ = time.time()
    print("\n calculating B_d2 ...", flush = True)
    dm1mo, B_d2 = make_gradient_rdm(t1, T_KL, l1, L_KL, l2lt2_oo, l2lt2_vv, dtype2)
    del l2lt2_oo, l2lt2_vv
    print(" B_d2 time:   ", f"{time.time() - t_:.6f}", "s", flush = True)

    del t1, l1, T_KL, L_KL
    del xo, yv
    del Rvo_TKL_minus_a, Rvo_TKL_plus_a

    # ---- RHF Coulomb and exchange response in the MO basis ----
    def gradient_veff(dm1mo):
        veff = torch.zeros((nmo, nmo), dtype = dtype, device = device)
        for _, _, B_Q in Prefetch((B_Q_pq,), naux, aux_block):
            trace = (B_Q * dm1mo).sum(dim = (1, 2))
            veff += (B_Q * trace[:, None, None]).sum(dim = 0)
            exchange = B_Q @ dm1mo
            veff -= 0.5 * torch.sum(exchange @ B_Q.transpose(1, 2), dim = 0)
            del trace, exchange, B_Q
        return veff

    def response_matvec(zvo):
        # Avo[a,i,b,j] z[b,j] with Avo = 4 (ai|bj) - (ab|ij) - (aj|bi)
        result = (- Dai) * zvo
        for _, _, R in Prefetch((Rpq,), ntheta, xchunk_ab):
            Rvo, Rvv, Roo = R[:, v, o], R[:, v, v], R[:, o, o]
            trace = (Rvo * zvo).sum(dim = (1, 2))
            result += 4.0 * (Rvo * trace[:, None, None]).sum(dim = 0) / ntheta
            result -= torch.sum((Rvv @ zvo) @ Roo.transpose(1, 2), dim = 0) / ntheta
            result -= torch.sum((Rvo @ zvo.T) @ Rvo, dim = 0) / ntheta
            del Rvo, Rvv, Roo, trace, R
        return result

    # Rpq
    rng_sri = torch.Generator(device = device)
    rng_sri.manual_seed(seed_bank(seed_index)[0])
    theta_P = torch.randint(0, 2, (ntheta, naux), dtype = dtype, device = device, generator = rng_sri)
    theta_P = 2.0 * theta_P - 1.0
    Rpq = ntheta_empty((ntheta, nmo, nmo), dtype, device, inp.cpu_offload)
    xchunk_ab = max(1, min(ntheta, xchunk))
    for s in range(0, ntheta, xchunk_ab):
        e = min(s + xchunk_ab, ntheta)
        R = torch.zeros((e - s, nmo, nmo), dtype = dtype, device = device)
        for q0, q1, B_Q in Prefetch((B_Q_pq,), naux, aux_block):
            R += (theta_P[s:e, q0:q1] @ B_Q.reshape(B_Q.shape[0], -1)).reshape(-1, nmo, nmo)
            del B_Q
        Rpq[s:e] = R
        del R
    del theta_P, rng_sri

    # ---- Z-vector (orbital response) equation ----
    t_ = time.time()

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    # response RHS: Imat (2-RDM) plus the 1-RDM veff contribution
    Imat = torch.zeros((nmo, nmo), dtype = dtype, device = device)
    for _, _, B_Q, D in Prefetch((B_Q_pq, B_d2), naux, aux_block):
        Imat -= (B_Q.transpose(1, 2) @ D).sum(dim = 0)
        del B_Q, D
    Xvo = 2.0 * gradient_veff(dm1mo)[v, o] + Imat[o, v].T - Imat[v, o]
    if maxiter < 1 or r_convergence < 0:
        raise ValueError("Invalid response iteration controls")
    if torch.any(Dai == 0).item() or not torch.isfinite(Dai).all().item():
        raise RuntimeError("Invalid orbital energy denominators")
    zvo = torch.zeros((nvir, nocc), dtype = dtype, device = device)

    z_all = torch.empty((0, nvir * nocc), dtype = dtype, device = device)
    e_all = torch.empty((0, nvir * nocc), dtype = dtype, device = device)
    residual = Xvo.clone()
    response_residual = torch.linalg.vector_norm(residual)
    response_niter = 0

    print("\n starting THC-sRI-CCSD z-vector iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
    title = "  iter    Z rms   "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    for i in range(1, maxiter + 1):
        if response_residual.item() <= r_convergence:
            break
        diis_active = flag_diis and 4 <= i <= maxiter
        zvo_old = zvo.clone()
        zvo += residual / Dai

        if flag_diis:
            if i == 4:
                print("  start DIIS", flush = True)
            if diis_active:
                z_all = torch.cat([z_all, zvo.reshape(1, -1)], dim = 0)
                e_all = torch.cat([e_all, (zvo - zvo_old).reshape(1, -1)], dim = 0)
                z_all, e_all, z_new = diis_cal(z_all, e_all, diis_max_count, dtype, device, dtype)
                zvo = diis_factor * zvo + (1.0 - diis_factor) * z_new.reshape(nvir, nocc)
                del z_new

        dz = torch.sqrt(torch.mean((zvo - zvo_old) ** 2))
        del zvo_old
        residual = response_matvec(zvo) + Xvo
        response_residual = torch.linalg.vector_norm(residual)
        response_niter = i
        print("%4d  %12.4e" % (i, dz.item()), flush = True)
        if not torch.isfinite(response_residual).item():
            raise RuntimeError("Nonfinite response residual")
        if response_residual.item() <= r_convergence:
            break

    print(separator, flush = True)
    if response_residual.item() > r_convergence:
        raise RuntimeError(f"Z-vector equation did not converge in {response_niter} iterations: residual {response_residual.item():.3e}, tolerance {r_convergence:.3e}")
    print(" THC-sRI-CCSD z-vector equation converged in", response_niter, "iterations!", flush = True)
    print(" THC-sRI-CCSD z-vector equation time:    %.6f s" % (time.time() - t_), flush = True)
    del Xvo, residual, z_all, e_all, response_residual, response_niter
    del Rpq

    # fold the z-vector into the 1-RDM off-diagonal block
    dm1mo[v, o] = zvo
    dm1mo[o, v] = zvo.T
    del zvo

    z_vector = dm1mo[v, o].clone()

    print("", flush = True)
    print_amplitudes_t1(z_vector, name = "Z")
    if m_print:
        print("\nZ-vector:\n", z_vector.cpu().numpy(), flush = True)
    del z_vector

    # ---- energy-weighted density ----
    Imat[v, o] = Imat[o, v].T.clone()
    epsilon = torch.cat((eo, ev))
    zeta = 0.5 * (epsilon[:, None] + epsilon[None, :])
    del epsilon
    zeta[v, o] = eo[None, :]
    zeta[o, v] = eo[:, None]
    Wmo = zeta * dm1mo - 0.5 * (Imat + Imat.T)
    del zeta, Imat
    Wmo[o, o] += gradient_veff(2.0 * dm1mo)[o, o]
    Wmo[o, o] += 2.0 * torch.diag(eo)
    Wao = C @ Wmo @ C.T
    del Wmo

    # ---- separable part of the two-particle density ----
    occ_diag = torch.zeros((nmo, nmo), dtype = dtype, device = device)
    occ_diag[o, o] = torch.eye(nocc, dtype = dtype, device = device)
    for Q0, Q1, B_Q, D in Prefetch((B_Q_pq, B_d2), naux, aux_block):
        tr_dm1 = torch.einsum('Qpq, pq->Q', B_Q, dm1mo)
        tr_occ = B_Q[:, o, o].diagonal(dim1 = 1, dim2 = 2).sum(dim = 1)
        dm1_B = dm1mo @ B_Q[:, o, :].transpose(1, 2)
        D += 2.0 * tr_dm1[:, None, None] * occ_diag
        D += 2.0 * tr_occ[:, None, None] * dm1mo
        D[:, :, o] -= dm1_B
        D[:, o, :] -= dm1_B.transpose(1, 2)
        D += 4.0 * tr_occ[:, None, None] * occ_diag
        D[:, o, o] -= 2.0 * B_Q[:, o, o]
        B_d2[Q0:Q1] = D
        del tr_dm1, tr_occ, dm1_B, B_Q, D
    dm1ao = C @ dm1mo @ C.T + 2.0 * Cocc @ Cocc.T
    del dm1mo, B_Q_pq, occ_diag

    # ---- auxiliary-space density of the two-particle density ----
    D_P_uv = ntheta_empty((naux, norb, norb), dtype, device, True)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        D_P_pq = torch.zeros((P1 - P0, nmo, nmo), dtype = dtype, device = device)
        for Q0, Q1, D in Prefetch((B_d2,), naux, aux_block):
            D_P_pq += torch.einsum('PQ, Qpq->Ppq', V_inv_half[P0:P1, Q0:Q1].to(dtype), D)
            del D
        D_P_uv[P0:P1] = (C @ D_P_pq) @ C.T
        del D_P_pq
    del B_d2

    # ---- RI integral derivatives ----
    mf_grad = mf.nuc_grad_method()

    # K_P_uv = (V^-1/2 B)_P_uv is built one auxiliary block at a time.
    B_Q_ab_work = torch.einsum('QP, Puv->Quv', V_inv_half.to(dtype), A_ab)
    del A_ab
    M_PQ = torch.zeros((naux, naux), dtype = dtype, device = device)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        K_P_uv = torch.einsum('PQ, Quv->Puv', V_inv_half[P0:P1].to(dtype), B_Q_ab_work)
        for Q0, Q1, D_Q_uv in Prefetch((D_P_uv,), naux, aux_block):
            M_PQ[P0:P1, Q0:Q1] = torch.einsum('Puv, Quv->PQ', K_P_uv, D_Q_uv)
            del D_Q_uv
        del K_P_uv
    M_PQ = 0.5 * (M_PQ + M_PQ.T)
    del B_Q_ab_work, V_inv_half

    # Three-center derivatives, streamed over the auxiliary index.
    ip1_np = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e_ip1', aosym = 's1', comp = 3)
    ao_de = torch.zeros((3, norb), dtype = dtype, device = device)
    for P0, P1, D_chunk in Prefetch((D_P_uv,), naux, aux_block):
        ip1 = torch.tensor(ip1_np[:, :, :, P0:P1], dtype = dtype, device = device)
        ao_de += - 2.0 * torch.einsum('xuvP, Puv->xu', ip1, D_chunk)
        del ip1, D_chunk
    del ip1_np
    ip2_np = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e_ip2', aosym = 's1', comp = 3)
    aux_de = torch.zeros((3, naux), dtype = dtype, device = device)
    for P0, P1, D_chunk in Prefetch((D_P_uv,), naux, aux_block):
        ip2 = torch.tensor(ip2_np[:, :, :, P0:P1], dtype = dtype, device = device)
        aux_de[:, P0:P1] += - torch.einsum('xuvP, Puv->xP', ip2, D_chunk)
        del ip2, D_chunk
    del ip2_np, D_P_uv
    metric_ip1 = torch.tensor(auxmol.intor('int2c2e_ip1', comp = 3), dtype = dtype, device = device)
    aux_de += torch.einsum('xPQ, PQ->xP', metric_ip1, M_PQ)
    del metric_ip1, M_PQ

    # ---- electronic and nuclear gradient ----
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = torch.tensor(mf_grad.get_ovlp(mol), dtype = dtype, device = device)
    aoslices = mol.aoslice_by_atom()
    auxslices = auxmol.aoslice_by_atom()
    grad_elec = torch.empty((mol.natm, 3), dtype = dtype, device = device)
    for ia in range(mol.natm):
        p0, p1 = aoslices[ia, 2:]
        q0, q1 = auxslices[ia, 2:]
        h1 = torch.tensor(hcore_deriv(ia), dtype = dtype, device = device)
        grad_elec[ia] = torch.einsum('xuv, vu->x', h1, dm1ao)
        grad_elec[ia] -= 2.0 * torch.einsum('xuv, uv->x', s1[:, p0:p1], Wao[p0:p1])
        grad_elec[ia] += ao_de[:, p0:p1].sum(dim = 1) + aux_de[:, q0:q1].sum(dim = 1)
        del h1
    del s1, Wao, dm1ao, ao_de, aux_de, auxmol

    grad_nuc = torch.tensor(mf_grad.grad_nuc(mol), dtype = dtype, device = device)

    gradient = grad_elec + grad_nuc
    del grad_elec, grad_nuc

    print("\n THC-sRI-CCSD gradient (Hartree/Bohr):", flush = True)
    print("  atom           x               y               z", flush = True)
    g = gradient.cpu().numpy()
    for ia, r in enumerate(g):
        print("   %-4s   % .10f   % .10f   % .10f" % (mol.elements[ia], r[0], r[1], r[2]), flush = True)

    # ---- outputs (dataclass) ----
    out = replace(out,
        gradient = gradient,
    )
    # ---- workspace for ... ----
    state = dict(
    )
    return out, state


# =====================================================================
# Memory prediction: CPU/GPU tensor footprints of all enabled solvers.
# =====================================================================

def estimate_memory_usage(inp, norb, ninterp, n_amp, nocc, nvir, ntheta, diis_max_count, naux,
                          *, mp2_on_host = False, rank_ao_block = None, amp_rank_limit = None, ncore = 0):
    # ---- dimensions and storage ----
    if min(norb, ninterp, n_amp, nocc, nvir, naux, ntheta) <= 0:
        raise ValueError("Invalid orbital, auxiliary or THC dimensions for the memory estimate")
    elem = torch.empty((), dtype = inp.dtype).element_size()
    elem2 = torch.empty((), dtype = inp.dtype2).element_size()
    gb = 1.0e9
    nmo = nocc + nvir
    ov = nocc * nvir
    cuda = inp.device.type == 'cuda'
    offload = cuda and inp.cpu_offload

    k2 = n_amp * n_amp
    m2 = ninterp * ninterp
    xchunk = max(1, inp.xchunk or 1)
    xblk = min(ntheta, xchunk)
    aux_block = max(1, min(naux, inp.aux_block or 16))

    # ---- ground-state working sets ----
    # Persistent ntheta buffers
    r_mo = nmo * nmo + 2 * ov
    r_bytes = ntheta * (norb * nmo + r_mo) * elem
    gs_cpu = r_bytes if offload or not cuda else 0.0
    gs_gpu = r_bytes if cuda and not offload else 0.0

    # CPU offload keeps current and next chunks; dtype conversion adds one copy
    prefetch_copies = 2.0 if offload else 0.0
    copy_elem = elem2 if inp.dtype != inp.dtype2 else 0.0
    r_stage = xblk * r_mo * (prefetch_copies * elem + copy_elem)

    # Projected residual, orbital-gap spectrum and x-chunk chains.
    gap_workspace = 4.0 * k2 + n_amp * nmo
    gs_static = (8.0 * k2 + 2.0 * m2 + 2.0 * (n_amp + ninterp) * nmo + 8.0 * nmo * nmo) * elem2
    if inp.flag_diis:
        gs_static += (4.0 * elem + 2.0 * elem2) * diis_max_count * ov
    gs_work = gs_static + (gap_workspace + 8.0 * xblk * k2) * elem2 + r_stage

    # dec_T uses the same placement policy in the iterations and triples step.
    dec_mode = dec_t_mode(inp.cpu_dec_t)
    spectral_work = 4.0 * k2 * elem2
    sample_intermediate = min(n_amp * ov, xblk * n_amp * min(nocc, nvir))
    sampling_work = (k2 + xblk * (3.0 * n_amp + 2.0 * ov) + sample_intermediate) * elem2
    dec_cpu_work = dec_gpu_work = 0.0
    if not cuda or dec_mode == 'cpu':
        dec_cpu_work = max(spectral_work, sampling_work)
        if cuda:
            dec_cpu_work += n_amp * nmo * elem2
    elif dec_mode == 'hybrid':
        dec_cpu_work = spectral_work
        dec_gpu_work = sampling_work
    else:
        dec_gpu_work = max(spectral_work, sampling_work)

    # The old sample pair is live until the replacement pair is ready.
    extra_pair = 2.0 * ntheta * ov * elem
    if cuda:
        if offload and dec_mode == 'cpu' and inp.async_cpu_dec_t:
            dec_snapshot = k2 * elem2
        else:
            dec_snapshot = 0.0
        gs_cpu += dec_cpu_work + dec_snapshot + (extra_pair if offload else 0.0)
        gs_gpu += max(gs_work, gs_static + dec_gpu_work + (0.0 if offload else extra_pair))
    else:
        gs_cpu += max(gs_work, gs_static + dec_cpu_work + extra_pair)

    iteration_cpu, iteration_gpu = gs_cpu, gs_gpu

    # ---- common-factor fitting ----
    fit_rank = amp_rank_limit or n_amp
    n_mp2 = ov if ov <= 512 else min(ov, ninterp + fit_rank)
    n_fit = n_mp2 + naux
    mp2_gpu_columns = cuda and mp2_on_host and ov > 512
    mp2_work = 3 * ov * n_mp2 * elem2 + (5 * n_mp2 ** 2 + ninterp ** 2) * 8.0
    if mp2_gpu_columns:
        # Host pair tiles replace the full pair matrix.
        mp2_pair_tile = max(1, min(ov, (128 << 20) // (16 * max(ninterp, fit_rank))))
        mp2_work += (nmo * ninterp + 2 * ov) * elem2 + (3 * mp2_pair_tile * ninterp + 2 * ov) * 8.0
    else:
        mp2_work += ov * ninterp * elem2
    fit_host = ov * n_mp2 * elem2 if mp2_on_host else 0.0
    cp_work = 0.0
    fit_work = 0.0 if mp2_on_host else mp2_work
    if mp2_gpu_columns:
        mp2_column_work = (nocc * ninterp + ov + 2 * ninterp) * elem2
        mp2_spectrum_tile = max(1, min(ov, (128 << 20) // (16 * n_mp2)))
        # The FP64 Gram and eigenvector matrix occupy the GPU in separate passes.
        mp2_spectrum_work = 8 * n_mp2 ** 2 + (16 + elem2) * n_mp2 * mp2_spectrum_tile
        fit_work = max(mp2_column_work, mp2_spectrum_work)
    if fit_rank < ov:
        # Bound the packed host target and a possible layout copy.
        fit_host += 2 * ov * n_fit * elem2
        fit_budget = max(64 << 20, int(0.10 * torch.cuda.mem_get_info(inp.device)[0])) if cuda else 2 << 30
        fit_wblk = max(1, min(fit_rank, int(fit_budget / (4 * ov * elem2))))
        fit_pblk = max(1, min(n_fit, int(fit_budget / (4 * nocc * max(nvir, fit_rank) * elem2))))
        # The CP prefetcher keeps two target blocks in VRAM.
        fit_staging = 2 * ov * fit_pblk
        cp_work = (4 * n_fit * fit_rank + 6 * fit_rank * fit_rank + 2 * ov * fit_wblk
                   + fit_staging + 2 * nocc * fit_rank * fit_pblk) * elem2
        # Projection keeps only a mode tile on device when c_amp resides on the host.
        mp2_basis = ov * n_mp2 * elem2
        if mp2_on_host:
            cp_work += 2 * min(mp2_basis, max(512 << 20, ov * elem2))
            cp_work += 3 * fit_rank * n_mp2 * elem2
        else:
            cp_work += 2 * mp2_basis
        if cuda or n_fit * ov * elem2 > fit_budget:
            init_work = 4 * n_fit * n_fit
            cached_init = cuda and use_adaptive_thc_rank(inp, fixed_rank = inp.flag_ccsd_t)
            if cached_init:
                # Successive adaptive trials retain eigenvectors and initial factors on the host.
                fit_host += (n_fit * n_fit + fit_rank * nmo) * elem2
                col_block = max(1, min(ov, fit_budget // (4 * n_fit * elem2)))
                rank_batch = max(1, min(fit_rank, 64, fit_budget // (4 * ov * elem2)))
                init_work += max(2 * n_fit * col_block,
                                 2 * ov * rank_batch + n_fit * rank_batch + 2 * fit_rank * nmo)
            cp_work += init_work * elem2
        else:
            n_svd = min(n_fit, ov)
            cp_work += (n_fit * n_svd + n_svd * ov + fit_rank * ov) * elem2
        fit_work = max(fit_work, cp_work)
    fit_static = (2 * ninterp * ninterp + 2 * (ninterp + n_amp) * nmo + 4 * nmo * nmo) * elem2
    gap_fit_work = 8.0 * (5 * k2 + n_amp * nmo)
    fit_work = max(fit_work, gap_fit_work) + fit_static

    # Only RC_o, RC_v and Rov have been allocated when fitting starts.
    fit_r_bytes = ntheta * (norb * nmo + ov) * elem
    # Deterministic fitting buffers are host-resident independently of sRI offload.
    fit_ri_host = naux * ov * elem2
    raw_ao_host = naux * norb * norb * 8.0
    metric_bytes = naux * naux * elem
    retained_ri_host = raw_ao_host if inp.flag_ccsd_t else 0.0
    retained_ri_metric = metric_bytes if inp.flag_ccsd_t else 0.0
    if cuda:
        gs_gpu = max(gs_gpu, fit_work + retained_ri_metric + (0.0 if offload else fit_r_bytes))
        fit_cpu_work = max(fit_host, mp2_work) if mp2_on_host else fit_host
        gs_cpu = max(gs_cpu, fit_cpu_work + fit_ri_host + retained_ri_host + (fit_r_bytes if offload else 0.0))
    else:
        gs_cpu = max(gs_cpu, fit_static + max(mp2_work, cp_work + fit_host, gap_fit_work) + fit_ri_host
                     + fit_r_bytes + retained_ri_host + retained_ri_metric)

    # Bound the earlier ERI block sizes with device capacity instead of current free memory.
    eri_budget = max(64 << 20, torch.cuda.mem_get_info(inp.device)[1] // 10) if cuda else 2 << 30
    eri_q_block = max(1, min(naux, eri_budget // (4 * nocc * max(nvir, ninterp) * elem2)))
    eri_rank_block = max(1, min(ninterp, eri_budget // (4 * ov * elem2)))
    # Old/new factors, the identity and Gram matrices remain live during updates.
    eri_factors = 2 * ninterp * (nmo + naux) + 3 * ninterp * ninterp
    # Bound block staging and layout copies for resident and offloaded RI data.
    eri_q_staging = 2 * eri_q_block * ov
    eri_xy = eri_q_staging + 2 * ov * eri_rank_block
    eri_tau = eri_q_staging + 2 * eri_q_block * nocc * ninterp + naux * ninterp
    eri_solve = 3 * ninterp * ninterp + 2 * ninterp * max(naux, nmo)
    eri_cached_ut = ov * ninterp if eri_rank_block == ninterp else 0
    eri_work = (eri_factors + max(eri_xy, eri_tau, eri_solve + eri_cached_ut)) * elem2
    eri_work += 4 * nmo * nmo * elem2
    # Bound the blocked Gram initializer and its batched projections.
    eri_col = max(1, min(ov, eri_budget // (4 * naux * elem2)))
    eri_batch = max(1, min(ninterp, 64, eri_budget // (4 * ov * elem2)))
    eri_stage = naux * eri_col
    eri_gram = 4 * naux * naux + 2 * eri_stage
    eri_svd = ov + nocc * nocc + nvir * nvir
    eri_projection = naux * ninterp + max(eri_stage + eri_batch * (ov + naux + eri_col), eri_batch * (ov + naux) + eri_svd)
    eri_work = max(eri_work, max(eri_gram, eri_projection) * elem2)

    eri_cpu = fit_ri_host + retained_ri_host + (fit_r_bytes if offload or not cuda else 0.0)
    eri_gpu = eri_work + retained_ri_metric + (0.0 if offload else fit_r_bytes) if cuda else 0.0
    if not cuda:
        eri_cpu += eri_work + retained_ri_metric
    gs_cpu = max(gs_cpu, eri_cpu)
    gs_gpu = max(gs_gpu, eri_gpu)

    # RI construction and sample generation precede the reduced-space iterations.
    if rank_ao_block is None:
        rank_ao_block = max(1, min(norb, (512 << 20) // (8 * naux * norb)))
    rank_tile = rank_ao_block * naux * norb * 8.0
    rank_work = rank_tile + 5 * naux * naux * 8.0

    def ao_ri_workspace(nrows, coefficient_elem):
        tile_width = rank_ao_block * norb
        row_bytes = elem + 3 * coefficient_elem
        pblk = max(1, min(naux, (128 << 20) // (tile_width * elem)))
        rowblk = max(1, min(nrows, (512 << 20) // (tile_width * row_bytes)))
        return tile_width * (pblk * elem + rowblk * row_bytes)

    # The half-transformed occupied factors remain live while forming B_l_Q_ov.
    ri_projection = 2 * aux_block * nocc * (norb + nvir) * elem2
    ri_work = max(rank_work, metric_bytes + max(ao_ri_workspace(naux, elem2), ri_projection))
    ri_half_host = naux * nocc * norb * elem2
    ri_host = raw_ao_host + max(rank_tile if cuda else 0.0, fit_ri_host + ri_half_host)
    # The random signs and metric weights are full matrices. AO slabs are tiled.
    theta_bytes = ntheta * naux * elem
    sample_block = max(1, min(ntheta, 1024, int(2.0e8 / (norb * norb * 8))))
    orbital_work = 2 * sample_block * nocc * (norb + nvir) * elem
    sample_work = metric_bytes + max(3.0 * theta_bytes,
                                     theta_bytes + ao_ri_workspace(ntheta, elem), orbital_work)
    sample_host = raw_ao_host + fit_ri_host + (fit_r_bytes if offload or not cuda else 0.0)
    if cuda:
        gs_gpu = max(gs_gpu, ri_work, sample_work + (0.0 if offload else fit_r_bytes))
        gs_cpu = max(gs_cpu, ri_host, sample_host)
    else:
        gs_cpu = max(gs_cpu, ri_work + ri_host, sample_work + sample_host)

    # ---- CCSD(T) ----
    # (T) retains raw RI factors during energy iterations and adds independent samples.
    triples_cpu = triples_gpu = 0.0
    if inp.flag_ccsd_t:
        gs_cpu = max(gs_cpu, iteration_cpu + retained_ri_host + (0.0 if cuda else retained_ri_metric))
        if cuda:
            gs_gpu = max(gs_gpu, iteration_gpu + retained_ri_metric)
        triples_samples = ntheta * (nmo * nmo + ov) * elem
        triples_half = ntheta * norb * nmo * elem
        triples_ri_work = max(metric_bytes + theta_bytes + 3 * xblk * naux * elem,
                              theta_bytes + ao_ri_workspace(ntheta, elem))
        # Prefetched inputs coexist with the weighted and unweighted moment blocks.
        triples_prefetch = prefetch_copies * (norb * nmo + nmo * nmo + 3.0 * ov)
        triples_contraction = xblk * (triples_prefetch + 41.0 * nocc * nocc + nvir * nvir + 16.0 * ov) * elem
        triples_work = 10.0 * k2 * elem2 + max(triples_contraction, dec_gpu_work if cuda else dec_cpu_work)
        triples_host = r_bytes + triples_samples if offload or not cuda else 0.0
        triples_device = r_bytes + triples_samples if cuda and not offload else 0.0
        half_host = triples_half if offload or not cuda else 0.0
        triples_cpu = triples_host + max(retained_ri_host + half_host, dec_cpu_work)
        if cuda:
            half_device = 0.0 if offload else triples_half
            triples_gpu = triples_device + max(triples_work, half_device + triples_ri_work)
        else:
            triples_cpu = triples_host + max(triples_work, retained_ri_host + half_host + triples_ri_work)

    # ---- excited state ----
    eom_stages = []
    output_host = 0.0
    ground_device = ((4 * k2 + m2 + (n_amp + ninterp) * nmo + 3 * nmo * nmo + n_amp) * elem2
                     + norb * (2 * nmo + ncore) * elem)
    roots_requested = max(0, inp.nroot or 0)
    for singlet, enabled in ((True, inp.singlet), (False, inp.triplet)):
        if not enabled or not roots_requested:
            continue
        use_tda = inp.flag_cis == 'pyscf' and nmo + ncore <= inp.cis_self_nmo
        nguess = min(roots_requested + (3 if inp.flag_davidson else 0), ov)
        pair_guesses = not use_tda and inp.flag_davidson and nguess == ov
        internal_cis = not use_tda and not pair_guesses and ov > 1
        if internal_cis:
            nguess = min(nguess, ov - 1)
        # Use the adaptive response rank cap before the fit is available.
        columns, width, shifts = min(8, ov), min(32, ov) + min(8, ov), 16
        fit_roots = 1 if inp.flag_davidson else max(1, nguess)
        pair_budget = columns * min(nocc, nvir)
        products = 2 * max(1, nguess) * pair_budget
        if inp.flag_davidson:
            products = max(pair_budget, min(ov, products))
        rank = min(ov, products)
        channels = 1 if singlet else 2
        n_dim = ov + channels * rank * rank
        if singlet:
            nroot = min(roots_requested, ov + rank * (rank + 1) // 2)
        else:
            nphysical = ov + nocc * (nocc - 1) * nvir * (nvir - 1) // 4 + ov * (ov - 1) // 2
            nroot = min(roots_requested, nphysical, ov + rank * (rank - 1))
        guesses_host = nguess * (2 * ov + 1) * 8.0
        nwork = 1 if inp.flag_davidson else nroot
        solver_host = guesses_host + (nguess + 12 * nwork + 8) * n_dim * elem2
        if inp.flag_davidson:
            max_space = min(max(40, 20 * nwork), n_dim)
            # Triplet also retains the metric basis and its stacked copy.
            solver_host += ((5 if singlet else 8) * max_space * n_dim + 8 * max_space ** 2) * elem2
            solver_host += 3 * max(0, nroot - 1) * n_dim * elem2
        elif inp.flag_diis:
            history_elem = elem if singlet else elem2
            solver_host += (2 * nroot * history_elem + 2 * history_elem + 2 * elem2) * (diis_max_count + 1) * n_dim

        p2 = products ** 2
        # Response probes are always host-resident. The secondary samples follow offload.
        probe_bytes = ntheta * (rank * elem2 + (0 if singlet else ov))
        sample_width = ov if singlet else products
        sample_bytes = ntheta * sample_width * elem2
        factor_count = nroot if inp.flag_davidson else 1
        result_bytes = (nroot * (ov + channels * p2 + 1) + factor_count * products * nmo) * elem2
        eom_host = output_host + solver_host + probe_bytes + 2 * result_bytes
        eom_host += sample_bytes if offload else 0.0
        retained = (nroot - 1) * (ov + channels * p2 + products * nmo + 1) * elem2 if inp.flag_davidson else 0

        eom_static = (6 * p2 + 4 * products * n_amp + 3 * products * ninterp + products * nmo + 3 * nmo * nmo) * elem2
        if singlet:
            eom_static += (products + n_amp) * ov * elem2
        else:
            eom_static += (6 * products * ninterp + 2 * products * nmo) * elem2

        # The smaller rank at which chunk sizes start to decrease can use more memory.
        chunk_rank = min(products, int(n_amp * (xchunk / xblk) ** 0.5))
        eom_batch = 0.0
        cross_batch = 0.0
        for batch_rank in (products, chunk_rank):
            eom_xblk = max(1, min(ntheta, int(xchunk * (n_amp / max(n_amp, batch_rank)) ** 2)))
            batch_p2 = batch_rank ** 2
            batch_probe_width = min(ov, batch_rank)
            batch_sample_width = ov if singlet else batch_rank
            stage = r_mo * (prefetch_copies * elem + copy_elem)
            stage += prefetch_copies * batch_sample_width * elem2
            if cuda:
                stage += 2 * batch_probe_width * elem2 if singlet else (batch_probe_width + ov) * elem2 + 2 * ov
            elif not singlet:
                stage += ov * elem2
            if singlet:
                # Barred ground-state legs and response quadratic legs run in separate calls.
                chain = max(12 * batch_rank * n_amp, 11 * batch_p2) + 6 * max(batch_rank, n_amp) * nmo + 4 * nmo * nmo
            else:
                # Mixed ground legs coexist early. Bare ovov THC adds its own square tiles.
                chain = max(8 * batch_rank * n_amp + 5 * batch_p2,
                            3 * batch_p2 + 8 * batch_rank * ninterp + 4 * m2)
                chain += 6 * max(batch_rank, n_amp, ninterp) * nmo + 6 * nmo * nmo
            eom_batch = max(eom_batch, eom_xblk * (stage + chain * elem2))
            if retained and not singlet:
                cross_chain = 3 * batch_p2 + 8 * batch_rank * nmo + 2 * ov
                cross_batch = max(cross_batch, eom_xblk * (cross_chain * elem2 + 2 * ov))
        # Core accumulators coexist with batches. Final amplitudes coexist with their output copies.
        eom_batch += (13 if singlet else 32) * p2 * elem2
        if retained:
            eom_batch = max(eom_batch, cross_batch + (8 * p2 + 2 * products * nmo) * elem2)
        eom_work = eom_static + max(eom_batch, nwork * (ov + 2 * p2) * elem2)
        eom_work += sample_bytes if not offload else 0.0

        ri_block = max(1, min(aux_block, (128 << 20) // (8 * norb ** 2)))
        tile = max(1, min(4, (32 << 20) // (ov * width * elem2)))
        unpack_host = 8.0 * ri_block * norb ** 2
        snapshot = 8.0 * channels * width * ov
        prep_host = guesses_host + unpack_host + retained + (fit_roots * snapshot if offload else 0.0)
        prep_train = (shifts + (2 * tile + channels + 3) * width) * ov * elem2
        prep_train += ri_block * (norb ** 2 + 3 * norb * nocc + nocc ** 2 + 4 * ov + tile * width) * elem2
        prep_train += max(3 * snapshot + 8.0 * (nocc ** 2 + nvir ** 2), (24.0 + elem2) * columns * ov)
        prep_train += 8.0 * fit_roots * channels * (2 * ov + 2 * rank)
        prep_train += fit_roots * snapshot if not offload else 0.0
        # The response overlap and Sylvester spectrum use separate quadratic workspaces.
        prep_overlap = (6 * p2 + 2 * products * nmo) * elem2 + 6 * p2 * 8.0
        prep_work = max(prep_train, prep_overlap)

        # CIS RI caches are freed before fitting the response basis.
        cis_work = 0.0
        cis_host = guesses_host
        if internal_cis:
            cis_elements = nocc ** 2 + nvir ** 2 + (ov if singlet else 0)
            cis_cache = naux * cis_elements * elem2
            ncv = min(ov, max(20, 2 * nguess + 1))
            cis_host += max(unpack_host, (ov * (ncv + 4) + ncv * (ncv + 8)) * elem2)
            cis_host += cis_cache if offload else 0.0
            cis_ri = ri_block * (norb ** 2 + norb * nmo + cis_elements)
            cis_action = ri_block * (prefetch_copies * cis_elements + 4 * ov)
            cis_work = (norb * (nmo + ncore) + max(cis_ri, cis_action)) * elem2
            cis_work += cis_cache if not offload else 0.0
        elif pair_guesses:
            cis_host = max(cis_host, 2 * ov ** 2 * elem2)
        elif use_tda:
            # PySCF TDA applies the AO response in batches on the host.
            cis_host += 8.0 * nguess * (4 * ov + 3 * norb ** 2)

        if cuda:
            eom_gpu = ground_device + max(cis_work, prep_work, eom_work) + (0.0 if offload else r_bytes)
            eom_cpu = max(output_host + max(cis_host, prep_host), eom_host) + (r_bytes if offload else 0.0)
        else:
            eom_gpu = 0.0
            prep_cpu = output_host + max(cis_host + cis_work, prep_host + prep_work)
            eom_cpu = ground_device + r_bytes + max(prep_cpu, eom_host + eom_work)
        eom_stages.append(('singlet excited state' if singlet else 'triplet excited state', eom_cpu, eom_gpu))
        output_host += result_bytes

    # ---- lambda multiplier ----
    # Lambda keeps T, M, S, L, two L residuals and five K-square intermediates
    lm_work = (14.0 * k2 + m2) * elem2 + 2.0 * (n_amp + ninterp) * nmo * elem2
    # The previous Lambda densities remain live until update_l1 returns the new pair.
    l2lt2_bytes = (nocc * nocc + nvir * nvir) * elem2
    lm_work += 8.0 * xblk * k2 * elem2 + r_stage + 2.0 * l2lt2_bytes
    lm_work += (4.0 * elem + 2.0 * elem2) * diis_max_count * ov if inp.flag_diis else 0.0
    # Lambda releases the AO half-transforms.
    lm_samples = ntheta * r_mo * elem
    lm_cpu = lm_samples if offload or not cuda else 0.0
    if cuda:
        lm_gpu = lm_work + (0.0 if offload else lm_samples)
    else:
        lm_gpu = 0.0
        lm_cpu += lm_work

    # ---- gradient ----
    k_work = (2.0 * k2 + m2 + 2.0 * (n_amp + ninterp) * nmo) * elem2
    bq = naux * nmo * nmo * elem
    rpq = ntheta * nmo * nmo * elem
    dec_rdm = 6.0 * ntheta * ov * elem
    a3 = naux * norb * norb * elem
    v2 = naux * naux * elem
    dp = a3
    q_work = 2.0 * aux_block * nmo * nmo * elem2
    x_work = 6.0 * xblk * ov * (prefetch_copies * elem + copy_elem)
    theta = ntheta * naux * elem

    # Sampled density contractions carry both auxiliary and stochastic batch axes.
    density_auxblk = max(1, min(aux_block, int(2.0e8 / max(1.0, xchunk * nmo * nmo * 8))))
    density_work = 2.0 * density_auxblk * xblk * nmo * nmo * elem2
    # The final Lambda density pair is reused during the density build.
    rdm_gpu = a3 + v2 + k_work + max(q_work + x_work + density_work, dec_gpu_work if cuda else dec_cpu_work) + l2lt2_bytes
    rdm_gpu += 0.0 if offload else 2.0 * bq + dec_rdm
    rpq_gpu = a3 + v2 + max(3.0 * theta, theta + (2 * xblk + prefetch_copies * aux_block) * nmo * nmo * elem)

    # During Rpq construction both persistent MO RI arrays are still live:
    # B_Q_pq and the just-built B_d2, in addition to the full Rpq output.
    rpq_gpu += 0.0 if offload else 2.0 * bq + rpq

    z_samples = xblk * (prefetch_copies * nmo * nmo + max(3 * ov, nvir * nvir + ov)) * elem
    z_rhs = (1 + 2 * prefetch_copies) * aux_block * nmo * nmo * elem
    z_gpu = a3 + v2 + max(z_samples, z_rhs)
    z_gpu += 0.0 if offload else 2.0 * bq + rpq
    if inp.flag_diis:
        z_gpu += 6 * elem * diis_max_count * ov

    # D_P_uv construction keeps A_ab, V_inv_half, and (without offload)
    # the full B_d2 resident while one auxiliary block is transformed.
    dp_gpu = a3 + v2 + (0.0 if offload else bq)
    # D_P_pq and its AO-transformed temporary are both created in inp.dtype
    # (not dtype2) in the D_P_uv phase.
    dp_gpu += aux_block * ((1 + prefetch_copies) * nmo * nmo + norb * (nmo + norb)) * elem

    # M_PQ construction releases A_ab after forming B_Q_ab_work;
    # D_P_uv is an always-host NthetaBuffer and is therefore accounted for
    # by dp_cpu rather than this GPU working set.
    m_chunk = (3 if cuda else 1) * aux_block * norb * norb * elem
    m_gpu = max(2 * a3 + v2, a3 + 2 * v2 + m_chunk, a3 + 4 * v2)

    # NumPy keeps full float64 derivatives on CPU; only one block reaches CUDA.
    deriv_gpu = v2 + 5 * aux_block * norb * norb * elem
    deriv_host = 3 * raw_ao_host
    metric_deriv_host = 3 * naux * naux * 8.0

    rdm_cpu = dec_cpu_work + (2.0 * bq + dec_rdm if offload else 0.0) if cuda else 0.0
    rpq_cpu = 2.0 * bq + rpq if offload else 0.0
    dp_cpu = dp + (bq if offload else 0.0)
    if cuda:
        grad_cpu = max(raw_ao_host, rdm_cpu, rpq_cpu, dp_cpu, dp + deriv_host, metric_deriv_host)
        grad_gpu = max(rdm_gpu, rpq_gpu, z_gpu, dp_gpu, m_gpu, deriv_gpu, 4 * v2)
    else:
        grad_cpu = max(raw_ao_host + a3, rdm_gpu, rpq_gpu, z_gpu, dp_cpu + dp_gpu, dp + m_gpu,
                       dp + deriv_host + v2 + 3 * aux_block * norb * norb * elem, metric_deriv_host + 4 * v2)
        grad_gpu = 0.0

    # Stages that the input switches off are not allocated
    if not (inp.flag_lambda or inp.flag_gradient):
        lm_cpu = 0.0
        lm_gpu = 0.0
    if not inp.flag_gradient:
        grad_cpu = 0.0
        grad_gpu = 0.0

    if inp.flag_lambda or inp.flag_gradient:
        lm_cpu += output_host
    if inp.flag_gradient:
        grad_cpu += output_host

    # ---- enabled stages ----
    # PySCF keeps double-precision AO/MO arrays and packed RI factors on the host.
    reference_host = (8 * norb * norb + norb + naux * norb * (norb + 1) / 2) * 8.0
    stages = [('ground state', gs_cpu + reference_host, gs_gpu)]
    if inp.flag_ccsd_t:
        stages.append(('CCSD(T)', triples_cpu + reference_host, triples_gpu))
    stages.extend((name, cpu + reference_host, gpu) for name, cpu, gpu in eom_stages)
    if inp.flag_lambda or inp.flag_gradient:
        stages.append(('lambda multiplier', lm_cpu + reference_host, lm_gpu))
    if inp.flag_gradient:
        stages.append(('z-vector + gradient', grad_cpu + reference_host, grad_gpu))

    # ---- memory estimate output ----
    print("\n === memory working-set estimate ===", flush = True)
    print(" GPU:", "Yes" if cuda else "No", flush = True)
    print(" dtype bytes: %d / %d, CPU offload: %s" % (elem, elem2, offload), flush = True)
    for name, cpu, gpu in stages:
        line = " %-23s GPU %6.2f GB   CPU %6.2f GB" % (name + ':', gpu / gb, cpu / gb)
        print(line, flush = True)
    if cuda:
        free, total = torch.cuda.mem_get_info(inp.device)
        print("  (device total %.2f GB, currently free %.2f GB)" % (total / gb, free / gb), flush = True)
    print("", flush = True)


# =====
# Main
# =====

def solve_thc_sri_ccsd(inp):
    """
    Run the full THC-sRI-CCSD calculation.
    """
    t_start = time.time()
    if inp.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(inp.device)
    print(" device:", inp.device, flush = True)
    print(" basis:", inp.basis, flush = True)
    print(" atom:", flush = True)
    for line in inp.atom.strip().splitlines():
        z, x, y, c = line.split()
        print(f"    {z:>2s} {float(x):12.6f} {float(y):12.6f} {float(c):12.6f}", flush = True)

    ### ground state energy ###
    out, state = solve_ground_state(inp)

    # excited-state energy
    if inp.nroot is not None and inp.nroot > 0 and (inp.singlet or inp.triplet):
        if inp.singlet:
            out = solve_singlet_excited_states(inp, out, state.copy())
        if inp.triplet:
            out = solve_triplet_excited_states(inp, out, state.copy())
    ### ground state lagrangian multiplier ###
    if inp.flag_lambda or inp.flag_gradient:
        out, state = solve_ground_state_multiplier(inp, out, state)
    else:
        state.clear()

    ### z-vector equation and gradient solution ###
    if inp.flag_gradient:
        out, state = solve_ground_state_grad(inp, out, state)
        state.clear()

    if inp.device.type == "cuda":
        torch.cuda.synchronize(inp.device)
        peak_alloc = torch.cuda.max_memory_allocated(inp.device) / 1.0e9
        peak_reserved = torch.cuda.max_memory_reserved(inp.device) / 1.0e9
        total_memory = torch.cuda.get_device_properties(inp.device).total_memory / 1.0e9
        print("\n [CUDA] peak GPU memory: allocated %.3f GB, reserved %.3f GB (device total %.3f GB)" % (
            peak_alloc, peak_reserved, total_memory), flush = True)
    print("\n total_elapsed_seconds: %.6f s" % (time.time() - t_start), flush = True)
    return out, state

# ---- build the input (from test.py) and run the calculation ----
inp = CCSDInput(**inp_kwargs)
out, state = solve_thc_sri_ccsd(inp)
