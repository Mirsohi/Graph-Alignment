"""E2 (minor revision): witness quality versus detection power, with the TI output held fixed.

The witness floor Lambda(lam) >= lam*ell(w) + log rho(w) holds for EVERY configuration w with rho(w) > 0.
A weaker witness lowers the floor (less power); it cannot make the bound wrong.  Here the saved standard-TI
outputs are held fixed and only the witness changes.

Part A, variable selection (cached results only, no computation): results/bvs/*.json store, per instance,
  the candidate witnesses (greedy forward, lasso + backward elimination, backward elimination from the full
  model, best state visited by the 12 non-oracle MH chains) with log posterior ell(w)+log rho(w)
  (Bernoulli(h) prior, so log rho(w) = |w| log h + (p-|w|) log(1-h)), and the standard-TI estimate of log Z.
  Floor at lam = 1 is the candidate's log posterior.
Part B, proteins (saved standard-TI paths, results/r15/fpti_cert/<pair>_T21_s{101,102}.json, beta grid 0..3):
  counting measure (log rho = 0 for every permutation), floor beta*S(w).  Certified at beta = 3 iff
  3 S(w) > Lambda_FP(3), i.e. iff S(w) > S_req = Lambda_FP(3)/3.  Witnesses:
   (i)   cached graph-only witness (results/witness/<pair>.npy), as in the paper;
   (ii)  the best state the standard-TI run itself visited (max of the saved per-point maxima), free;
   (iii) controlled degradation: cached witness composed with r random transpositions (fixed seed);
   (iv)  NEW small searches: one annealing restart of the released protocol (gacert2.instances.find_witness,
         restarts=1) at reduced budgets 2^15, 2^17, 2^19 and the default per-restart budget, seeds 1 and 2,
         on the four reference pairs N.74, CL.64, O.19, N.141 (pre-specified: the paper's reference pairs);
   (v)   the known structural alignment pi_true (evaluation only; not available in practice).
Usage: python e2_witness_quality.py <supplement root (contains code/, data/, v3/)> <outdir> [--pilot]"""
import json, os, sys, time, glob, platform
import numpy as np

ROOT = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
PILOT = '--pilot' in sys.argv
sys.path.insert(0, os.path.join(ROOT, 'code'))
sys.path.insert(0, os.path.join(ROOT, 'v3', 'code'))
from gacert2.instances import load_instance, find_witness   # noqa: E402
from gacert.core import score                                # noqa: E402

V3 = os.path.join(ROOT, 'v3')
REF_PAIRS = ['pscdb_N_74', 'pscdb_CL_64', 'pscdb_O_19', 'pscdb_N_141']
DEGRADE_R = [1, 2, 5, 10, 20]
DEGRADE_SEED = 20261203
SEARCH_LOGT = [15, 17, 19, None]          # None = released default (2^21 if n <= 110 else 2^23)
SEARCH_SEEDS = [1, 2]
os.makedirs(OUT, exist_ok=True)


def part_a():
    rows = []
    for f in sorted(glob.glob(os.path.join(V3, 'results', 'bvs', '*.json'))):
        d = json.load(open(f))
        fp = float(d['evidence']['fp_ti'])
        ex = float(d['exact']['log_evidence']) if 'exact' in d else None
        h, p = d['h'], d['p']
        for name, c in d['candidates'].items():
            m = int(c['size'])
            lr = m * np.log(h) + (p - m) * np.log(1 - h)
            rows.append(dict(instance=d['name'], file=os.path.relpath(f, ROOT), design=d.get('design', 'suppressor'), p=p,
                             signal='weak' if 'weak' in d['name'] else 'strong', candidate=name,
                             selected=(name == d['witness']['source']), size=m, equals_truth=c.get('equals_truth'),
                             log_rho_w=float(lr), ell_w=(float(c['logpost'] - lr)), floor_at_1=float(c['logpost']),
                             fp_ti_at_1=fp, exact_log_Z=ex, certified=bool(c['logpost'] > fp),
                             margin=float(c['logpost'] - fp),
                             fp_true_error=(None if ex is None else ex - fp)))
    return rows


def degrade(w, r, rng):
    v = w.copy()
    n = len(v)
    for _ in range(r):
        i, j = rng.choice(n, 2, replace=False)
        v[i], v[j] = v[j], v[i]
    return v


def part_b():
    out = dict(pairs={}, searches=[])
    files = sorted(glob.glob(os.path.join(V3, 'results', 'r15', 'fpti_cert', '*_T21_s10[12].json')))
    cases = sorted(set(json.load(open(f))['case'] for f in files))
    if PILOT:
        cases = ['pscdb_O_19']
    for case in cases:
        A, B, pt, w, meta = load_instance(case)
        n = len(w)
        Sw = int(score(A, B, w))
        St = int(score(A, B, pt))
        runs = []
        for f in sorted(glob.glob(os.path.join(V3, 'results', 'r15', 'fpti_cert', f'{case}_T21_s10[12].json'))):
            d = json.load(open(f))
            b = np.array(d['path']['beta'])
            L = np.array(d['path']['Lambda_FP'])
            i3 = int(np.argmin(np.abs(b - 3.0)))
            assert abs(b[i3] - 3.0) < 1e-9
            sm = np.array(d['path']['smax'])
            bs = np.maximum.accumulate(sm)                       # best state visited so far by this run
            cw, co = b * Sw > L, b * bs > L
            extra = dict(beta_first_visit_best=float(b[int(np.argmax(sm >= sm.max()))]),
                         nucleation_beta=d.get('nucleation_beta'),
                         first_cert_beta_cached=(float(b[np.argmax(cw)]) if cw.any() else None),
                         first_cert_beta_own_best_so_far=(float(b[np.argmax(co)]) if co.any() else None))
            runs.append(dict(**extra, file=os.path.relpath(f, ROOT), seed=d['seed'], Lambda_FP_3=float(L[i3]),
                             S_req=float(L[i3] / 3.0), S_TI_best=int(max(d['path']['smax'])),
                             S_star_saved=int(d['S_star']), proposals_ti=int(d['proposals_ti'])))
            assert int(d['S_star']) == Sw, (case, d['S_star'], Sw)
        rng = np.random.default_rng(DEGRADE_SEED)
        deg = []
        for r in DEGRADE_R:
            v = degrade(w, r, rng)
            assert sorted(v.tolist()) == list(range(n))           # still a permutation: in the support
            deg.append(dict(r=r, S=int(score(A, B, v)), agree_with_w=float(np.mean(v == w))))
        wit = [dict(kind='cached graph-only witness', S=Sw)] + \
              [dict(kind=f'best state visited by standard TI (seed {ru["seed"]})', S=ru['S_TI_best']) for ru in runs] + \
              [dict(kind=f'cached witness + {g["r"]} random transpositions', S=g['S']) for g in deg] + \
              [dict(kind='known alignment pi_true (evaluation only)', S=St)]
        for x in wit:
            x['log_rho'] = 0.0
            x['floor_at_3'] = 3.0 * x['S']
            x['certified_per_seed'] = {str(ru['seed']): bool(3.0 * x['S'] > ru['Lambda_FP_3']) for ru in runs}
            x['margin_per_seed'] = {str(ru['seed']): float(3.0 * x['S'] - ru['Lambda_FP_3']) for ru in runs}
        out['pairs'][case] = dict(n=n, S_w=Sw, S_true=St, runs=runs, degraded=deg, witnesses=wit)
        print(case, n, 'Sw', Sw, 'Sreq', [round(ru['S_req'], 1) for ru in runs], 'S_TI', [ru['S_TI_best'] for ru in runs],
              'deg', [g['S'] for g in deg], 'S_true', St, flush=True)
    # new small searches on the reference pairs
    for case in (REF_PAIRS if not PILOT else ['pscdb_O_19']):
        A, B, pt, w, meta = load_instance(case)
        n = len(w)
        runs = out['pairs'][case]['runs']
        for lt in (SEARCH_LOGT if not PILOT else [15, 17]):
            T = (2 ** 21 if n <= 110 else 2 ** 23) if lt is None else 2 ** lt
            for s in (SEARCH_SEEDS if not PILOT else [1]):
                t0 = time.time()
                v = find_witness(A, B, restarts=1, T=T, seed=s)
                sec = time.time() - t0
                S = int(score(A, B, v))
                assert sorted(v.tolist()) == list(range(n))
                out['searches'].append(dict(case=case, n=n, budget='default' if lt is None else f'2^{lt}', T=T,
                                            proposals=int(T + T // 8), seconds=sec, seed=s, S=S,
                                            S_w_cached=out['pairs'][case]['S_w'],
                                            frac_of_one_T21_run=float((T + T // 8) / runs[0]['proposals_ti']),
                                            certified_per_seed={str(ru['seed']): bool(3.0 * S > ru['Lambda_FP_3']) for ru in runs},
                                            margin_per_seed={str(ru['seed']): float(3.0 * S - ru['Lambda_FP_3']) for ru in runs}))
                print('search', case, lt, s, S, f'{sec:.1f}s', flush=True)
    return out


if __name__ == '__main__':
    t0 = time.time()
    res = dict(config=dict(REF_PAIRS=REF_PAIRS, DEGRADE_R=DEGRADE_R, DEGRADE_SEED=DEGRADE_SEED,
                           SEARCH_LOGT=[x if x is not None else 'default' for x in SEARCH_LOGT], SEARCH_SEEDS=SEARCH_SEEDS,
                           pilot=PILOT),
               part_a=part_a())
    res['part_b'] = part_b()
    res['meta'] = dict(wall_seconds=time.time() - t0, python=platform.python_version(), numpy=np.__version__)
    json.dump(res, open(os.path.join(OUT, 'e2_results.json' if not PILOT else 'e2_pilot.json'), 'w'), indent=1)
    print('done', res['meta'])
