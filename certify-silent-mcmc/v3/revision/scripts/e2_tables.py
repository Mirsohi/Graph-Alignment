"""E2 tables from <E2 dir>/e2_results.json.  Usage: python e2_tables.py <E2 dir> <table dir>"""
import csv, json, os, sys, collections
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
r = json.load(open(os.path.join(src, 'e2_results.json')))
A, B, SR = r['part_a'], r['part_b']['pairs'], r['part_b']['searches']
summ = {}

# ---------------- Part A: variable selection (cached)
with open(os.path.join(out, 'e2_vs_candidates.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    cols = ['instance', 'design', 'p', 'signal', 'candidate', 'selected', 'size', 'equals_truth', 'log_rho_w', 'ell_w',
            'floor_at_1', 'fp_ti_at_1', 'exact_log_Z', 'certified', 'margin', 'fp_true_error', 'file']
    w.writerow(cols)
    for x in A:
        w.writerow([('' if x[c] is None else (f'{x[c]:.4f}' if isinstance(x[c], float) else x[c])) for c in cols])
cnt = collections.OrderedDict()
for x in A:
    key = (x['design'], x['p'], x['signal'], x['candidate'])
    cnt.setdefault(key, [0, 0])
    cnt[key][0] += int(x['certified'])
    cnt[key][1] += 1
with open(os.path.join(out, 'e2_vs_summary.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['design', 'p', 'signal', 'candidate', 'certified', 'instances'])
    for k, v in sorted(cnt.items()):
        w.writerow(list(k) + v)
strong = [x for x in A if x['signal'] == 'strong']
by_cand = collections.OrderedDict()
for name in ['greedy', 'lasso_backward', 'backward_full', 'best_visited']:
    xs = [x for x in strong if x['candidate'] == name]
    by_cand[name] = (sum(x['certified'] for x in xs), len(xs))
sel = [x for x in strong if x['selected']]
by_cand['selected (best log posterior)'] = (sum(x['certified'] for x in sel), len(sel))
summ['vs_strong_by_candidate'] = by_cand
summ['vs_selected_not_certified'] = [dict(instance=x['instance'], margin=x['margin'], fp_true_error=x['fp_true_error'])
                                     for x in A if x['selected'] and not x['certified']]

# ---------------- Part B: proteins (saved FP-TI held fixed)
R = [1, 2, 5, 10, 20]
with open(os.path.join(out, 'e2_protein_pairs.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['pair', 'n', 'S_w_cached', 'S_true', 'S_req_s101', 'S_req_s102', 'S_TI_best_s101', 'S_TI_best_s102',
                'cert_cached_all_seeds'] + [f'S_w_plus_{k}_transp' for k in R] + [f'cert_plus_{k}_all_seeds' for k in R])
    for case, p in sorted(B.items()):
        ru = {str(x['seed']): x for x in p['runs']}
        wit = {x['kind']: x for x in p['witnesses']}
        cc = all(wit['cached graph-only witness']['certified_per_seed'].values())
        degS = [g['S'] for g in p['degraded']]
        degC = [all(wit[f'cached witness + {k} random transpositions']['certified_per_seed'].values()) for k in R]
        w.writerow([case, p['n'], p['S_w'], p['S_true'], f"{ru['101']['S_req']:.1f}", f"{ru['102']['S_req']:.1f}",
                    ru['101']['S_TI_best'], ru['102']['S_TI_best'], cc] + degS + degC)
kinds = collections.OrderedDict()
for case, p in B.items():
    for x in p['witnesses']:
        k = x['kind']
        if k.startswith('best state visited'):
            continue
        kinds.setdefault(k, [0, 0, 0])
        kinds[k][0] += int(all(x['certified_per_seed'].values()))
        kinds[k][1] += int(any(x['certified_per_seed'].values()))
        kinds[k][2] += 1
# run-level: a run's own best visited state against the same run's TI output
own = [0, 0]
own_eq = 0
for case, p in B.items():
    for ru in p['runs']:
        own[0] += int(3.0 * ru['S_TI_best'] > ru['Lambda_FP_3'])
        own[1] += 1
        own_eq += int(ru['S_TI_best'] == p['S_w'])
summ['protein_pairs_by_witness'] = kinds
allruns = [ru for p in B.values() for ru in p['runs']]
cr = [ru for ru in allruns if ru['first_cert_beta_cached'] is not None]
summ['protein_runs_own_best_state'] = dict(
    certified_runs_at_3=own[0], runs=own[1], runs_where_own_best_equals_S_w=own_eq,
    median_beta_first_visit_best=float(np.median([ru['beta_first_visit_best'] for ru in allruns])),
    runs_nucleated_before_first_visit_best=sum(1 for ru in allruns if ru['nucleation_beta'] is not None
                                               and ru['nucleation_beta'] <= ru['beta_first_visit_best']),
    runs_with_nucleation=sum(1 for ru in allruns if ru['nucleation_beta'] is not None),
    certified_runs_cached=len(cr),
    own_best_so_far_first_cert_later_or_never=sum(1 for ru in cr if ru['first_cert_beta_own_best_so_far'] is None
                                                  or ru['first_cert_beta_own_best_so_far'] > ru['first_cert_beta_cached']),
    median_first_cert_beta_cached=float(np.median([ru['first_cert_beta_cached'] for ru in cr])),
    median_first_cert_beta_own=float(np.median([ru['first_cert_beta_own_best_so_far'] for ru in cr
                                                if ru['first_cert_beta_own_best_so_far'] is not None])))
summ['protein_pairs_S_true_equals_S_w'] = sum(int(p['S_true'] == p['S_w']) for p in B.values())
gaps = [min(3 * p['S_w'] - ru['Lambda_FP_3'] for ru in p['runs']) for p in B.values()]
summ['protein_min_seed_margin_nats'] = dict(median=float(np.median(gaps)), min=float(np.min(gaps)), max=float(np.max(gaps)))
dS1 = [p['S_w'] - p['degraded'][0]['S'] for p in B.values()]
summ['protein_score_drop_one_transposition'] = dict(median=float(np.median(dS1)), min=int(min(dS1)), max=int(max(dS1)))
with open(os.path.join(out, 'e2_protein_summary.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['witness', 'pairs_certified_all_seeds', 'pairs_certified_any_seed', 'pairs'])
    for k, v in kinds.items():
        w.writerow([k] + v)
    w.writerow(['best state visited by the same standard-TI run (run level)', own[0], '', f'{own[1]} runs'])
with open(os.path.join(out, 'e2_searches.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['pair', 'n', 'budget_per_restart', 'proposals', 'fraction_of_one_2^21_FP_TI_run', 'seconds', 'seed', 'S',
                'S_w_cached', 'certified_s101', 'certified_s102'])
    for s in SR:
        w.writerow([s['case'], s['n'], s['budget'], s['proposals'], f"{s['frac_of_one_T21_run']:.4f}", f"{s['seconds']:.2f}",
                    s['seed'], s['S'], s['S_w_cached'], s['certified_per_seed']['101'], s['certified_per_seed']['102']])

# ---------------- compact LaTeX
k = summ['protein_pairs_by_witness']
v = summ['vs_strong_by_candidate']
tex = r"""%% E2 (generated by e2_tables.py). Same saved standard-TI output for every witness; floors are rigorous for every witness.
\begin{tabular}{lc}
\toprule
Witness & Standard TI certified too low \\
\midrule
\multicolumn{2}{l}{\emph{Variable selection, 24 strong-signal instances, $\lambda=1$}}\\
Greedy forward search & %d/%d \\
Lasso support + backward elimination & %d/%d \\
Backward elimination from the full model & %d/%d \\
Best state visited by 12 MH chains & %d/%d \\
Selected witness (best log posterior) & %d/%d \\
\midrule
\multicolumn{2}{l}{\emph{Proteins, 22 pairs, $\beta=3$, both seeds at $2^{21}$}}\\
Cached graph-only witness & %d/22 \\
Witness with 1 / 2 / 5 random transpositions & %d / %d / %d \\
\bottomrule
\end{tabular}
""" % (*v['greedy'], *v['lasso_backward'], *v['backward_full'], *v['best_visited'], *v['selected (best log posterior)'],
       k['cached graph-only witness'][0], k['cached witness + 1 random transpositions'][0],
       k['cached witness + 2 random transpositions'][0], k['cached witness + 5 random transpositions'][0])
open(os.path.join(out, 'e2_summary.tex'), 'w').write(tex)
json.dump(summ, open(os.path.join(src, 'e2_summary.json'), 'w'), indent=1)
print(tex)
print(json.dumps(summ, indent=1))
