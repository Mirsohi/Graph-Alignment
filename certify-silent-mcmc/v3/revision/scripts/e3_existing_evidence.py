"""E3 (minor revision): what the EXISTING random-start / witness-start runs say about a multi-start strategy.
No new sampling.  Reads only saved results of the supplement:
  v3/results/silent_graph/*.json   16 correlated ER pairs x 4 beta offsets; 4 random-start + 4 witness-start MH chains
  v3/results/summary_v1chains.json 22 protein pairs x 5 beta; 4 random-start + 4 witness-start chains (2^21 each)
  v3/results/gt_comparison.json    5 reference instances; MH from random starts (MH-r) and witness starts (MH-w)
A random start lands in the diffuse phase and the witness start is an optimised configuration in the condensed phase,
so each cell is a two-start design of the kind a multi-start optimiser would supply.  It is NOT a dedicated
multi-start benchmark (no clustering of optimiser outputs, no re-weighting of modes).
Usage: python e3_existing_evidence.py <supplement root> <outdir>"""
import json, os, sys, glob, csv
import numpy as np

ROOT, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
V3 = os.path.join(ROOT, 'v3')
os.makedirs(OUT, exist_ok=True)
res = {}

# ---- synthetic silent regime
cells = []
for f in sorted(glob.glob(os.path.join(V3, 'results', 'silent_graph', '*.json'))):
    d = json.load(open(f))
    for r in d['rows']:
        g = {x['start']: x for x in r['groups']}
        cr = [c['nuC'] for c in g['random']['chains']]
        cw = [c['nuC'] for c in g['witness']['chains']]
        cells.append(dict(tag=d['tag'], witness_found_planted=bool(d['Sw'] >= d['S_planted']), dbeta=r['dbeta'],
                          w_ref=r['w_GT'], w_twophase=r['w_twophase'], occ_random=float(np.mean(cr)),
                          occ_witness=float(np.mean(cw)), rhat_random=g['random']['rhat'], rhat_witness=g['witness']['rhat'],
                          rhat_alarm_random=g['random']['rhat_alarm'], rhat_alarm_witness=g['witness']['rhat_alarm']))
ok = [c for c in cells if c['witness_found_planted']]


def stats(cs):
    pool = np.array([abs(0.5 * (c['occ_random'] + c['occ_witness']) - c['w_ref']) for c in cs])
    tp = np.array([abs(c['w_twophase'] - c['w_ref']) for c in cs])
    er = np.array([abs(c['occ_random'] - c['w_ref']) for c in cs])
    ew = np.array([abs(c['occ_witness'] - c['w_ref']) for c in cs])
    return dict(cells=len(cs),
                starts_disagree_by_more_than_0_2=int(sum(abs(c['occ_random'] - c['occ_witness']) > 0.2 for c in cs)),
                starts_disagree_by_more_than_0_5=int(sum(abs(c['occ_random'] - c['occ_witness']) > 0.5 for c in cs)),
                both_groups_pass_rhat_1_01_when_disagree_0_5=int(sum((abs(c['occ_random'] - c['occ_witness']) > 0.5)
                                                                     and not c['rhat_alarm_random'] and not c['rhat_alarm_witness'] for c in cs)),
                err_equal_weight_pool_median=float(np.median(pool)), err_equal_weight_pool_max=float(pool.max()),
                err_random_group_median=float(np.median(er)), err_witness_group_median=float(np.median(ew)),
                err_witness_group_max=float(ew.max()),
                err_twophase_median=float(np.median(tp)), err_twophase_max=float(tp.max()))


res['silent_graph'] = dict(all_cells=stats(cells), witness_success_cells=stats(ok),
                           by_offset={str(db): stats([c for c in ok if abs(c['dbeta'] - db) < 1e-9]) for db in (-0.1, 0.03, 0.08, 0.15)},
                           note='occupancy = fraction of a chain\'s draws in C; group occupancy = mean over its 4 chains; '
                                'w_ref = window-profile reference weight of C; equal-weight pool = mean of the two groups')
with open(os.path.join(OUT, 'e3_silent_graph_cells.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    keys = list(cells[0].keys())
    w.writerow(keys)
    for c in cells:
        w.writerow([c[k] for k in keys])

# ---- proteins, standard runs (Appendix "Standard runs on proteins")
d = json.load(open(os.path.join(V3, 'results', 'summary_v1chains.json')))
pc = {}
for p, v in d['pairs'].items():
    for r in v['rows']:
        pc.setdefault((p, r['beta']), {}).setdefault(r['start'], []).append(r)
n = dis = both = 0
for (p, b), g in pc.items():
    if 'random' in g and 'witness' in g:
        n += 1
        o_r = np.mean([1 - r['nuD'] for r in g['random']])
        o_w = np.mean([1 - r['nuD'] for r in g['witness']])
        if abs(o_r - o_w) > 0.5:
            dis += 1
            both += int(all(r['rhat_pass'] for r in g['random']) and all(r['rhat_pass'] for r in g['witness']))
res['protein_v1chains'] = dict(pair_beta_cells=n, starts_disagree_by_more_than_0_5=dis,
                               both_groups_pass_rhat_1_01_when_disagree=both, table=d['table'],
                               note='nuD = fraction of a chain\'s draws in D; rhat_pass = group split-R-hat < 1.01 '
                                    '(analyze_v1chains.py); 4 chains of 2^21 per start type')

# ---- reference instances: MH from random vs witness starts (paper Table gt)
g = json.load(open(os.path.join(V3, 'results', 'gt_comparison.json')))
res['reference_instances_max_phase_weight_error'] = {
    k: dict(n=v['n'], twophase=v['summary']['twophase_single_run']['max_dw'], mh_random=v['summary']['mh_random']['max_dw'],
            mh_witness=v['summary']['mh_witness']['max_dw'], annealed=v['summary']['annealed']['max_dw'],
            pt_table_row=v['summary']['pt_tuned']['max_dw']) for k, v in g.items()}
json.dump(res, open(os.path.join(OUT, 'e3_results.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'protein_v1chains'}, indent=1))
print(json.dumps({k: v for k, v in res['protein_v1chains'].items() if k != 'table'}, indent=1))
