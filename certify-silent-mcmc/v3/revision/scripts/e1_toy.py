"""E1 (minor revision): a compact exact toy for the witness floor, stuck TI and two-phase TI.

Model (manuscript convention: mu_lam ∝ rho L^lam, Lambda(lam) = log sum_x rho(x) L(x)^lam):
  x in {0,1}^d, base measure rho(x) = 2^-d (uniform prior, so Lambda(0) = 0),
  witness w = (1,...,1), overlap k(x) = #{i: x_i = w_i} = number of ones,
  log-likelihood ell(x) = a * theta^(d - k(x))  (a at w, halved with every disagreeing bit when theta = 1/2).
  Regions: C = {k >= k0} (Hamming ball of radius r = d - k0 around w), D = {k < k0}.
Everything depends on x only through k, so every normaliser is an exact sum over the d+1 overlap levels
with binomial counts.  The lumped sums are checked against brute-force enumeration.

Local kernel: single-bit-flip Metropolis-Hastings (propose flipping one uniformly chosen bit), the analogue
of add/delete moves in variable selection.  A restricted chain rejects moves that leave its region.
The exact law of the overlap k under this kernel is a birth-death chain on {0..d}; we propagate that law
exactly to get the *expected* output of a finite-budget TI run, so quadrature error, finite-run bias and
sampling error can be separated.  The simulation itself uses the full-state bit chain.

Usage: python e1_toy.py <outdir>      (about 1-2 minutes on one laptop core)
Design (fixed after a timing pilot and an exact escape-probability calculation, before any reported run):
  d=40, a=56, theta=1/2, k0=37 (C = radius-3 Hamming ball), FP-TI with the paper's variable-selection
  schedule lam_i=(i/40)^4 and 2^16 steps per point; seeds 0-4.
"""
import json, os, sys, time, platform
import numpy as np
from scipy.special import gammaln, logsumexp, expit
from scipy.optimize import brentq
import numba

CFG = dict(d=40, a=56.0, theta=0.5, k0=37, grid='lam_i=(i/40)^4, i=0..40 (paper VS schedule)',
           n_grid=41, T=2 ** 16, burn=2 ** 14, seeds=[0, 1, 2, 3, 4],
           start_fp='uniform prior draw, warm start along the grid',
           start_D='uniform prior draw conditioned on D (rejection)', start_C='witness w',
           brute_d=24, budget_logT=[12, 14, 16, 18, 20], profile_lams=[0.3, 'lam_c', 1.0], validate=dict(lam_unres=0.2, lam_C=0.5, T=2 ** 20, seed=12345))
LOG2 = np.log(2.0)


# ---------------------------------------------------------------- exact, lumped by overlap level
class Toy:
    def __init__(self, d, a, theta, k0):
        self.d, self.a, self.theta, self.k0 = d, a, theta, k0
        k = np.arange(d + 1)
        self.k = k
        self.lr = gammaln(d + 1) - gammaln(k + 1) - gammaln(d - k + 1) - d * LOG2   # log rho({k(x)=k})
        self.ell = a * theta ** (d - k).astype(float)
        self.inC = k >= k0
        self.logrho_w = -d * LOG2
        self.logrhoC = logsumexp(self.lr[self.inC])
        self.logrhoD = logsumexp(self.lr[~self.inC])
        self.cD = -self.logrhoD                       # c_D = -log mu_0(D) (rho is normalised)

    def F(self, lam, region=None):
        v = self.lr + lam * self.ell
        if region == 'C':
            return logsumexp(v[self.inC])
        if region == 'D':
            return logsumexp(v[~self.inC])
        return logsumexp(v)

    def mean_ell(self, lam, region=None):
        v = self.lr + lam * self.ell
        m = np.ones(self.d + 1, bool) if region is None else (self.inC if region == 'C' else ~self.inC)
        p = np.exp(v[m] - logsumexp(v[m]))
        return float(p @ self.ell[m])

    def log_profile(self, lam):
        v = self.lr + lam * self.ell
        return v - logsumexp(v)

    def floor(self, lam, j=0):
        """witness floor lam*ell(w_j) + log rho(w_j) for a witness w_j at Hamming distance j from w"""
        return lam * self.a * self.theta ** j + self.logrho_w

    def lam_c(self):
        return brentq(lambda t: self.F(t, 'C') - self.F(t, 'D'), 0.0, 5.0, xtol=1e-14)

    def trapped(self, lam):
        """analytically specified trapped-chain limit (Prop. 1): exact D-conditional means, exact integral"""
        return self.F(lam, 'D') + self.cD

    def P(self, lam, kmin=0, kmax=None):
        """single-bit-flip MH transition matrix of the overlap k (exact image of the bit chain)"""
        d = self.d
        kmax = d if kmax is None else kmax
        P = np.zeros((d + 1, d + 1))
        for k in range(d + 1):
            up = (d - k) / d * min(1.0, np.exp(lam * (self.ell[k + 1] - self.ell[k]))) if k < d and k + 1 <= kmax else 0.0
            dn = k / d * min(1.0, np.exp(lam * (self.ell[k - 1] - self.ell[k]))) if k > 0 and k - 1 >= kmin else 0.0
            if k < kmin or k > kmax:
                continue
            if k < d and k + 1 <= kmax:
                P[k, k + 1] = up
            if k > 0 and k - 1 >= kmin:
                P[k, k - 1] = dn
            P[k, k] = 1.0 - up - dn
        return P

    def hitting_time_to_C(self, lam, k_start):
        """expected number of single-flip MH steps from overlap k_start until the chain first enters C"""
        P = self.P(lam)
        tr = np.where(~self.inC)[0]
        Q = P[np.ix_(tr, tr)]
        h = np.linalg.solve(np.eye(len(tr)) - Q, np.ones(len(tr)))
        return float(h[list(tr).index(k_start)])


@numba.njit(cache=False)
def _propagate(p, Pm, T, burn, ell):
    """exact law propagation: returns E[mean of ell over steps burn..T-1 (recorded after each step)], final law"""
    n = p.size
    q = p.copy()
    acc = 0.0
    for t in range(T):
        r = np.zeros(n)
        for i in range(n):
            if q[i] == 0.0:
                continue
            for j in range(max(0, i - 1), min(n, i + 2)):
                r[j] += q[i] * Pm[i, j]
        q = r
        if t >= burn:
            acc += q @ ell
    return acc / (T - burn), q


@numba.njit(cache=False)
def _survive(p, Pm, T, k0):
    """law propagation with the chain killed on entering {k >= k0}: returns the sub-probability law"""
    n = p.size
    q = p.copy()
    for t in range(T):
        r = np.zeros(n)
        for i in range(n):
            if q[i] == 0.0:
                continue
            for j in range(max(0, i - 1), min(n, i + 2)):
                r[j] += q[i] * Pm[i, j]
        for j in range(k0, n):
            r[j] = 0.0
        q = r
    return q


@numba.njit(cache=False)
def mh_bits(x, lam, T, burn, ell, kmin, kmax, seed):
    """single-bit-flip MH on {0,1}^d with uniform prior; witness = all ones; region kmin <= k <= kmax.
    Records after every step t >= burn.  Returns trace of k (post-burn), final x."""
    np.random.seed(seed)
    d = x.size
    k = 0
    for i in range(d):
        k += x[i]
    ks = np.empty(T - burn, np.int64)
    for t in range(T):
        i = np.random.randint(d)
        k2 = k + 1 if x[i] == 0 else k - 1
        if kmin <= k2 <= kmax:
            dl = lam * (ell[k2] - ell[k])
            if dl >= 0.0 or np.random.random() < np.exp(dl):
                x[i] = 1 - x[i]
                k = k2
        if t >= burn:
            ks[t - burn] = k
    return ks, x


def trapz(lams, m):
    return np.concatenate(([0.0], np.cumsum(0.5 * (m[1:] + m[:-1]) * np.diff(lams))))


def batch_se(v, nb=32):
    L = len(v) // nb
    bm = v[:nb * L].reshape(nb, L).mean(1)
    return float(bm.std(ddof=1) / np.sqrt(nb))


def split_rhat(chains):
    """classic split-R-hat (BDA3) over a list of equal-length 1-d traces"""
    ch = []
    for c in chains:
        h = len(c) // 2
        ch += [c[:h], c[h:2 * h]]
    ch = np.array(ch, float)
    n = ch.shape[1]
    W = ch.var(1, ddof=1).mean()
    B = n * ch.mean(1).var(ddof=1)
    if W == 0:
        return float('nan')
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


# ---------------------------------------------------------------- brute force
def brute_force(d, a, theta, k0, lams):
    x = np.arange(2 ** d, dtype=np.uint32)
    k = np.bitwise_count(x).astype(np.int64)
    ell = a * theta ** (d - k).astype(float)       # ell evaluated configuration by configuration
    lr = -d * LOG2
    inC = k >= k0
    out = []
    for lam in lams:
        v = lr + lam * ell
        out.append(dict(lam=lam, Lambda=float(logsumexp(v)), FC=float(logsumexp(v[inC])), FD=float(logsumexp(v[~inC]))))
    return out


def level_counts_by_enumeration(d, chunk=2 ** 24):
    cnt = np.zeros(d + 1, np.int64)
    for s in range(0, 2 ** d, chunk):
        x = np.arange(s, min(2 ** d, s + chunk), dtype=np.uint64)
        cnt += np.bincount(np.bitwise_count(x).astype(np.int64), minlength=d + 1)
    return cnt


# ---------------------------------------------------------------- main
def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    t_start = time.time()
    c = CFG
    toy = Toy(c['d'], c['a'], c['theta'], c['k0'])
    d, a = toy.d, toy.a
    lams = (np.arange(c['n_grid']) / (c['n_grid'] - 1)) ** 4
    lc = toy.lam_c()
    res = dict(config=c, model=dict(
        X='{0,1}^d', rho='uniform prior rho(x)=2^-d (normalised; Lambda(0)=0)', witness='w=(1,...,1)',
        overlap='k(x)=number of positions where x agrees with w', ell='a*theta^(d-k)',
        C='{k>=k0} (Hamming ball radius d-k0 around w)', D='{k<k0}', kernel='single-bit-flip MH'))

    # ---------------- exact quantities (ANALYTICAL)
    ex = dict(log_rho_w=toy.logrho_w, ell_w=float(toy.ell[d]), log_rho_C=toy.logrhoC, log_rho_D=toy.logrhoD,
              size_C=int(round(np.exp(toy.logrhoC + d * LOG2))), c_D=toy.cD, lam_c=lc)
    sC = lambda t: toy.F(t, 'C') - t * toy.ell[d] - toy.logrho_w
    EDc = toy.mean_ell(lc, 'D')
    ex['s_C_at_lam_c'] = float(sC(lc))
    ex['E_D_ell_at_lam_c'] = EDc
    ex['delta_bound'] = float((sC(lc) + toy.cD) / (toy.ell[d] - EDc))
    errcert = lambda t: toy.floor(t) - toy.trapped(t)
    lam_star = brentq(errcert, lc, 1.0, xtol=1e-14)
    ex['lam_first_certified_vs_trapped_limit'] = lam_star
    ex['actual_delay'] = lam_star - lc
    rows = []
    for t in sorted(set([0.0, 0.25, 0.5, round(lc, 6), lam_star, 0.6, 0.75, 1.0])):
        FC, FD, L = toy.F(t, 'C'), toy.F(t, 'D'), toy.F(t)
        hat = toy.trapped(t)
        r = dict(lam=t, Lambda=L, F_C=FC, F_D=FD, omega_C=float(expit(FC - FD)), floor=toy.floor(t),
                 trapped_limit=hat, Err=L - hat, Err_cert=toy.floor(t) - hat, s_C=float(sC(t)),
                 minus_log_mu_w=float(L - toy.floor(t)), E_ell=toy.mean_ell(t), E_D_ell=toy.mean_ell(t, 'D'),
                 E_C_ell=toy.mean_ell(t, 'C'))
        # Proposition 1 identities, checked numerically
        r['check_a'] = abs(r['Err'] - (np.log1p(np.exp(FC - FD)) - toy.cD))
        r['check_b'] = abs((r['Err'] - r['Err_cert']) - (r['s_C'] - np.log(r['omega_C'])))
        r['check_c'] = bool((r['Err_cert'] > 0) == (FD + toy.cD < toy.floor(t)))
        r['check_d'] = bool(r['Err_cert'] <= -r['s_C'] - toy.cD + 1e-12) if FC <= FD else None
        rows.append(r)
    ex['table'] = rows
    # profile, barrier and exact hitting times (single-flip MH)
    prof = {}
    for t in (0.3, lc, 1.0):
        lp = toy.log_profile(t)
        kD = int(np.argmax(np.where(~toy.inC, lp, -np.inf)))
        kCp = int(np.argmax(np.where(toy.inC, lp, -np.inf)))
        ks = kD + int(np.argmin(lp[kD:kCp + 1]))
        prof[f'{t:.4f}'] = dict(lam=t, log_p=lp.tolist(), k_diffuse_peak=kD, k_condensed_peak=kCp, k_saddle=ks,
                                barrier_from_D=float(lp[kD] - lp[ks]), barrier_from_C=float(lp[kCp] - lp[ks]),
                                exp_steps_D_peak_to_C=toy.hitting_time_to_C(t, kD))
    ex['profiles'] = prof
    # weaker witnesses (Hamming distance j from w): floors are valid for every j, power decreases
    ex['weaker_witnesses'] = [dict(j=j, ell=float(a * toy.theta ** j), log_rho=toy.logrho_w,
                                   floor_at_1=toy.floor(1.0, j),
                                   lam_cert_vs_trapped=(brentq(lambda t: toy.floor(t, j) - toy.trapped(t), 0.0, 1.0)
                                                        if toy.floor(1.0, j) > toy.trapped(1.0) else None))
                              for j in range(4)]
    # quadrature-only errors on the TI grid (exact means, no sampling)
    mfull = np.array([toy.mean_ell(t) for t in lams])
    mD = np.array([toy.mean_ell(t, 'D') for t in lams])
    mC = np.array([toy.mean_ell(t, 'C') for t in lams])
    Lex = np.array([toy.F(t) for t in lams])
    q_full = trapz(lams, mfull)
    q_trap = trapz(lams, mD)
    FD_q = toy.logrhoD + q_trap
    FC_q = toy.logrhoC + trapz(lams, mC)
    L2_q = np.logaddexp(FC_q, FD_q)
    ex['quadrature'] = dict(
        mixing_TI_at_1=float(q_full[-1]), mixing_TI_err_at_1=float(q_full[-1] - Lex[-1]),
        trapped_TI_quadrature_at_1=float(q_trap[-1]), trapped_limit_exact_at_1=toy.trapped(1.0),
        trapped_quadrature_err_at_1=float(q_trap[-1] - toy.trapped(1.0)),
        twophase_exact_means_at_1=float(L2_q[-1]), twophase_quadrature_err_at_1=float(L2_q[-1] - Lex[-1]),
        twophase_quadrature_max_abs_err=float(np.max(np.abs(L2_q - Lex))))

    # ---------------- exact expected output of a finite-budget FP-TI run (law propagation, no sampling)
    t0 = time.time()
    p = np.exp(toy.lr)                       # law of k for a uniform prior draw
    m_exp, pC_end = [], []
    for t in lams:
        mm, p = _propagate(p, toy.P(t), c['T'], c['burn'], toy.ell)
        m_exp.append(mm)
        pC_end.append(float(p[toy.inC].sum()))
    m_exp = np.array(m_exp)
    E_fp = trapz(lams, m_exp)
    budget = []
    for lt in c['budget_logT']:
        Tb = 2 ** lt
        pb, mb = np.exp(toy.lr), []
        for t in lams:
            mm, pb = _propagate(pb, toy.P(t), Tb, Tb // 4, toy.ell)
            mb.append(mm)
        ps = np.exp(toy.lr)
        for t in lams:
            ps = _survive(ps, toy.P(t), Tb, toy.k0)
        budget.append(dict(logT=lt, proposals_per_run=int(len(lams) * Tb), P_in_C_at_end=float(pb[toy.inC].sum()),
                           P_ever_entered_C=float(1.0 - ps.sum()),
                           expected_Lambda_hat_at_1=float(trapz(lams, np.array(mb))[-1])))
    ex['expected_fp_ti_by_budget'] = budget
    ex['expected_fp_ti'] = dict(Lambda_hat=E_fp.tolist(), at_1=float(E_fp[-1]), P_in_C_at_end_of_point=pC_end,
                                P_in_C_at_end=pC_end[-1], finite_run_bias_vs_trapped_quadrature_at_1=float(E_fp[-1] - q_trap[-1]),
                                seconds=time.time() - t0)
    # exact expected output of the finite-budget restricted chains (law propagation), two-phase TI
    pD = np.where(~toy.inC, np.exp(toy.lr - toy.logrhoD), 0.0)
    pCw = np.zeros(d + 1); pCw[d] = 1.0
    mDe, mCe = [], []
    for t in lams:
        mm, pD = _propagate(pD, toy.P(t, 0, toy.k0 - 1), c['T'], c['burn'], toy.ell); mDe.append(mm)
        mm, pCw = _propagate(pCw, toy.P(t, toy.k0, d), c['T'], c['burn'], toy.ell); mCe.append(mm)
    EFD = toy.logrhoD + trapz(lams, np.array(mDe))
    EFC = toy.logrhoC + trapz(lams, np.array(mCe))
    ex['expected_twophase'] = dict(
        E_FD_at_1=float(EFD[-1]), E_FC_at_1=float(EFC[-1]), FD_exact_at_1=toy.F(1.0, 'D'), FC_exact_at_1=toy.F(1.0, 'C'),
        FC_quadrature_only_at_1=float(FC_q[-1]), FD_quadrature_only_at_1=float(FD_q[-1]),
        finite_run_bias_FC_at_1=float(EFC[-1] - FC_q[-1]), finite_run_bias_FD_at_1=float(EFD[-1] - FD_q[-1]),
        plug_in_Lambda_of_expected_F_at_1=float(np.logaddexp(EFC[-1], EFD[-1])))
    res['exact'] = ex

    # ---------------- kernel validation (MEASURED)
    v = c['validate']
    rng = np.random.default_rng(v['seed'])
    x = rng.integers(0, 2, d).astype(np.int64)
    while x.sum() >= toy.k0:
        x = rng.integers(0, 2, d).astype(np.int64)
    ks, _ = mh_bits(x, v['lam_unres'], v['T'], v['T'] // 8, toy.ell, 0, d, int(rng.integers(2 ** 31)))
    emp = np.bincount(ks, minlength=d + 1) / len(ks)
    tv_u = 0.5 * np.abs(emp - np.exp(toy.log_profile(v['lam_unres']))).sum()
    ell_u = toy.ell[ks]
    xC = np.ones(d, np.int64)
    ksC, _ = mh_bits(xC, v['lam_C'], v['T'], v['T'] // 8, toy.ell, toy.k0, d, int(rng.integers(2 ** 31)))
    lpC = toy.lr + v['lam_C'] * toy.ell
    pC = np.where(toy.inC, np.exp(lpC - logsumexp(lpC[toy.inC])), 0.0)
    empC = np.bincount(ksC, minlength=d + 1) / len(ksC)
    res['validation'] = dict(
        unrestricted=dict(lam=v['lam_unres'], T=v['T'], TV_k=float(tv_u), mean_ell=float(ell_u.mean()),
                          se=batch_se(ell_u), exact_mean_ell=toy.mean_ell(v['lam_unres'])),
        restricted_C=dict(lam=v['lam_C'], T=v['T'], TV_k=float(0.5 * np.abs(empC - pC).sum()),
                          mean_ell=float(toy.ell[ksC].mean()), se=batch_se(toy.ell[ksC]),
                          exact_mean_ell=toy.mean_ell(v['lam_C'], 'C')),
        transition_matrix_detailed_balance_max_err=float(max(
            np.max(np.abs(np.exp(toy.log_profile(t))[:, None] * toy.P(t) - (np.exp(toy.log_profile(t))[:, None] * toy.P(t)).T))
            for t in (0.2, lc, 1.0))))

    # ---------------- simulation: FP-TI and two-phase TI, fixed seeds (MEASURED)
    runs = []
    T, burn = c['T'], c['burn']
    t0 = time.time()
    for seed in c['seeds']:
        rng = np.random.default_rng(seed)
        # standard (fixed-path) TI
        x = rng.integers(0, 2, d).astype(np.int64)
        m, se, kmean, maxell, inC_frac = [], [], [], [], []
        for t in lams:
            ks, x = mh_bits(x, float(t), T, burn, toy.ell, 0, d, int(rng.integers(2 ** 31)))
            e = toy.ell[ks]
            m.append(float(e.mean())); se.append(batch_se(e)); kmean.append(float(ks.mean()))
            maxell.append(float(e.max())); inC_frac.append(float(np.mean(ks >= toy.k0)))
        ks_last = ks
        L_fp = trapz(lams, np.array(m))
        # two-phase: D chain (prior draw conditioned on D), C chain (witness start), both upward
        xD = rng.integers(0, 2, d).astype(np.int64)
        while xD.sum() >= toy.k0:
            xD = rng.integers(0, 2, d).astype(np.int64)
        xC = np.ones(d, np.int64)
        mDs, mCs, edgeD, edgeC, seD, seC = [], [], [], [], [], []
        for t in lams:
            ksD, xD = mh_bits(xD, float(t), T, burn, toy.ell, 0, toy.k0 - 1, int(rng.integers(2 ** 31)))
            ksC, xC = mh_bits(xC, float(t), T, burn, toy.ell, toy.k0, d, int(rng.integers(2 ** 31)))
            mDs.append(float(toy.ell[ksD].mean())); mCs.append(float(toy.ell[ksC].mean()))
            seD.append(batch_se(toy.ell[ksD])); seC.append(batch_se(toy.ell[ksC]))
            edgeD.append(float(np.mean(ksD == toy.k0 - 1))); edgeC.append(float(np.mean(ksC == toy.k0)))
        jc = int(np.argmin(np.abs(lams - lc)))       # grid point nearest the exact transition (screen location)
        FD = toy.logrhoD + trapz(lams, np.array(mDs))
        FC = toy.logrhoC + trapz(lams, np.array(mCs))
        L2 = np.logaddexp(FC, FD)
        wtr = np.zeros(len(lams)); dl = np.diff(lams); wtr[:-1] += dl / 2; wtr[1:] += dl / 2
        se_FC1 = float(np.sqrt(np.sum((wtr * np.array(seC)) ** 2)))   # batch-means SE of F_C(1), points independent
        g = FC - FD
        i = int(np.argmax(g > 0))
        lc_hat = float(lams[i - 1] + (lams[i] - lams[i - 1]) * (-g[i - 1]) / (g[i] - g[i - 1]))
        # per-chain certificate at lambda = 0 (rigorous): log U(M) = Lambda(0) + M - ell(w) - log rho(w)
        M = maxell[-1]
        logU = 0.0 + M - toy.ell[d] - toy.logrho_w
        # greedy hill climb from the final FP-TI state: flip any bit that raises ell (first improvement)
        xg = x.copy()
        evals, flips = 0, 0
        improved = True
        while improved:
            improved = False
            for i2 in range(d):
                evals += 1
                if xg[i2] == 0:          # flipping a 0 to 1 raises k, hence ell (theta < 1)
                    xg[i2] = 1; flips += 1; improved = True
        runs.append(dict(seed=seed, fp=dict(Lambda_hat=L_fp.tolist(), at_1=float(L_fp[-1]), mean_ell=m, se=se,
                                            k_mean=kmean, frac_in_C=inC_frac, max_ell=maxell,
                                            err_at_1=float(toy.F(1.0) - L_fp[-1]),
                                            err_cert_at_1=float(toy.floor(1.0) - L_fp[-1]),
                                            certified_at_1=bool(toy.floor(1.0) > L_fp[-1]),
                                            first_certified_lam=(float(lams[np.argmax(toy.floor(lams) > L_fp)])
                                                                 if np.any(toy.floor(lams) > L_fp) else None),
                                            sampling_err_at_1=float(L_fp[-1] - E_fp[-1]),
                                            per_chain_cert_log10_U=float(logU / np.log(10)),
                                            k_trace_last_thin=ks_last[::64].tolist()),
                         twophase=dict(F_D=FD.tolist(), F_C=FC.tolist(), Lambda_hat=L2.tolist(), at_1=float(L2[-1]),
                                       err_at_1=float(L2[-1] - toy.F(1.0)), max_abs_err=float(np.max(np.abs(L2 - Lex))),
                                       omega_C=expit(g).tolist(), lam_c_hat=lc_hat, se_FC_at_1=se_FC1,
                                       FC_at_1=float(FC[-1]), FD_at_1=float(FD[-1]), se_ell_C=seC, edge_D_at_lam_c=edgeD[jc],
                                       edge_C_at_lam_c=edgeC[jc], edge_lam=float(lams[jc]), mean_ell_D=mDs, mean_ell_C=mCs),
                         greedy=dict(start_k=int(x.sum()), flips=flips, ell_evaluations=evals,
                                     reached_w=bool(xg.sum() == d))))
    sim_seconds = time.time() - t0
    # conventional diagnostic across the 5 FP-TI chains at lambda = 1 (post-burn draws)
    traces = [np.array(r['fp']['k_trace_last_thin'], float) for r in runs]
    res['runs'] = runs
    res['summary'] = dict(
        Lambda_exact_at_1=toy.F(1.0), floor_at_1=toy.floor(1.0), trapped_limit_at_1=toy.trapped(1.0),
        fp_at_1=[r['fp']['at_1'] for r in runs], fp_certified_at_1=[r['fp']['certified_at_1'] for r in runs],
        fp_first_certified_lam=[r['fp']['first_certified_lam'] for r in runs],
        fp_max_frac_in_C=[max(r['fp']['frac_in_C']) for r in runs],
        fp_sampling_err_at_1=[r['fp']['sampling_err_at_1'] for r in runs],
        twophase_at_1=[r['twophase']['at_1'] for r in runs], twophase_err_at_1=[r['twophase']['err_at_1'] for r in runs],
        twophase_max_abs_err=[r['twophase']['max_abs_err'] for r in runs],
        twophase_se_FC_at_1=[r['twophase']['se_FC_at_1'] for r in runs],
        twophase_lam_c_hat=[r['twophase']['lam_c_hat'] for r in runs],
        twophase_edge_at_lam_c=[max(r['twophase']['edge_D_at_lam_c'], r['twophase']['edge_C_at_lam_c']) for r in runs],
        split_rhat_k_at_1=split_rhat(traces), per_chain_cert_log10_U=[r['fp']['per_chain_cert_log10_U'] for r in runs],
        greedy_ell_evaluations=[r['greedy']['ell_evaluations'] for r in runs],
        proposals_per_fp_run=int(len(lams) * T), proposals_per_twophase_run=int(2 * len(lams) * T),
        simulation_seconds=sim_seconds)

    # ---------------- enumeration checks
    t0 = time.time()
    bd = c['brute_d']
    small = Toy(bd, a, c['theta'], bd - (d - c['k0']))
    bl = [0.0, 0.25, 0.5, 0.75, 1.0]
    bf = brute_force(bd, a, c['theta'], small.k0, bl)
    diffs = [max(abs(b['Lambda'] - small.F(b['lam'])), abs(b['FC'] - small.F(b['lam'], 'C')),
                 abs(b['FD'] - small.F(b['lam'], 'D'))) for b in bf]
    cnt = level_counts_by_enumeration(bd)
    binom = np.round(np.exp(gammaln(bd + 1) - gammaln(np.arange(bd + 1) + 1) - gammaln(bd - np.arange(bd + 1) + 1))).astype(np.int64)
    res['enumeration'] = dict(brute_d=bd, brute_k0=small.k0, brute_a=a, brute_lams=bl, brute_max_abs_diff=float(max(diffs)),
                              brute_level_counts_equal_binomial=bool(np.array_equal(cnt, binom)),
                              note='configuration-level enumeration of all 2^brute_d states of the same model family; '
                                   'the d=40 example uses the identical lumped code path',
                              seconds=time.time() - t0)
    res['meta'] = dict(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                       wall_seconds=time.time() - t_start, lams=lams.tolist(), Lambda_exact_grid=Lex.tolist(),
                       trapped_limit_grid=[toy.trapped(t) for t in lams], floor_grid=toy.floor(lams).tolist())
    json.dump(res, open(os.path.join(outdir, 'e1_results.json'), 'w'), indent=1)
    return res


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'E1'
    if '--pilot' in sys.argv:          # timing pilot: short chains, one seed (not used for any reported number)
        CFG.update(T=2 ** 12, burn=2 ** 10, seeds=[0])
    r = main(out)
    s = r['summary']
    print(json.dumps({k: v for k, v in r['exact'].items() if k not in ('table', 'profiles', 'expected_fp_ti')}, indent=1))
    print(json.dumps(s, indent=1))
    print(json.dumps(r['validation'], indent=1))
    print(json.dumps(r['enumeration'], indent=1))
    print('expected FP-TI at 1:', r['exact']['expected_fp_ti']['at_1'], 'P(in C at end):', r['exact']['expected_fp_ti']['P_in_C_at_end'])
