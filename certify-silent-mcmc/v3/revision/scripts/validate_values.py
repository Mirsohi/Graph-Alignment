"""Check every number reported for the single-bit example (Appendix H), the witness-quality check (Appendix I) and the multi-start comparison (Section 6, Appendix D) against the saved outputs.
Usage: python validate_values.py <outputs dir containing E1/ E2/ E3/>   -> prints PASS/FAIL per item, exits 1 on any FAIL"""
import json, os, sys
import numpy as np

O = sys.argv[1]
e1 = json.load(open(os.path.join(O, 'E1', 'e1_results.json')))
e2 = json.load(open(os.path.join(O, 'E2', 'e2_results.json')))
e2s = json.load(open(os.path.join(O, 'E2', 'e2_summary.json')))
e3 = json.load(open(os.path.join(O, 'E3', 'e3_results.json')))
ex, s = e1['exact'], e1['summary']
prof = ex['profiles']
bud = {b['logT']: b for b in ex['expected_fp_ti_by_budget']}
row1 = [r for r in ex['table'] if r['lam'] == 1.0][0]
sg = e3['silent_graph']['witness_success_cells']
by = e3['silent_graph']['by_offset']
ref = e3['reference_instances_max_phase_weight_error']
pairs = e2['part_b']['pairs']
srch = {(x['case'], x['budget'], x['seed']): x['S'] for x in e2['part_b']['searches']}
checks = [
    ('E1 |C|', ex['size_C'], 10701, 0),
    ('E1 log rho(C)', ex['log_rho_C'], -18.448, 5e-4),
    ('E1 lam_c', ex['lam_c'], 0.49511, 5e-6),
    ('E1 Lambda(1)', row1['Lambda'], 28.2741, 5e-5),
    ('E1 floor(1)', row1['floor'], 28.2741, 5e-5),
    ('E1 trapped(1)', row1['trapped_limit'], 0.00058, 5e-6),
    ('E1 Err_cert(1)', row1['Err_cert'], 28.2735, 5e-5),
    ('E1 s_C(lam_c)', ex['s_C_at_lam_c'], 3.9e-5, 1e-6),
    ('E1 delta', ex['delta_bound'], 7.0e-7, 1e-8),
    ('E1 barrier lam_c', prof[f"{ex['lam_c']:.4f}"]['barrier_from_D'], 13.0, 0.05),
    ('E1 barrier 1', prof['1.0000']['barrier_from_D'], 10.7, 0.05),
    ('E1 barrier 0.3', prof['0.3000']['barrier_from_D'], 14.8, 0.05),
    ('E1 hit 1', prof['1.0000']['exp_steps_D_peak_to_C'] / 1e6, 7.1, 0.05),
    ('E1 hit lam_c', prof[f"{ex['lam_c']:.4f}"]['exp_steps_D_peak_to_C'] / 1e7, 2.8, 0.05),
    ('E1 hit 0.3', prof['0.3000']['exp_steps_D_peak_to_C'] / 1e7, 5.2, 0.05),
    ('E1 weaker j=1 floor', ex['weaker_witnesses'][1]['floor_at_1'], 0.274, 5e-4),
    ('E1 weaker j=1 lam', ex['weaker_witnesses'][1]['lam_cert_vs_trapped'], 0.990, 5e-4),
    ('E1 quad mixing', ex['quadrature']['mixing_TI_err_at_1'], -0.031, 5e-4),
    ('E1 quad 2P', ex['quadrature']['twophase_quadrature_err_at_1'], -0.026, 5e-4),
    ('E1 P ever C 2^16', bud[16]['P_ever_entered_C'], 0.059, 5e-4),
    ('E1 P end C 2^16', bud[16]['P_in_C_at_end'], 0.024, 5e-4),
    ('E1 E hat 2^16', bud[16]['expected_Lambda_hat_at_1'], 0.246, 5e-4),
    ('E1 P ever C 2^20', bud[20]['P_ever_entered_C'], 0.622, 5e-4),
    ('E1 P end C 2^20', bud[20]['P_in_C_at_end'], 0.324, 5e-4),
    ('E1 all FP certified', all(s['fp_certified_at_1']), True, 0),
    ('E1 no FP in C', max(s['fp_max_frac_in_C']), 0.0, 0),
    ('E1 FP min', min(s['fp_at_1']), 0.00055, 5e-6),
    ('E1 FP max', max(s['fp_at_1']), 0.00063, 5e-6),
    ('E1 2P err min', min(s['twophase_err_at_1']), -0.152, 5e-4),
    ('E1 2P err max', max(s['twophase_err_at_1']), 0.026, 5e-4),
    ('E1 2P lam_c min', min(s['twophase_lam_c_hat']), 0.4947, 5e-5),
    ('E1 2P lam_c max', max(s['twophase_lam_c_hat']), 0.4978, 5e-5),
    ('E1 rhat', s['split_rhat_k_at_1'], 0.9998, 5e-5),
    ('E1 log10 U max', max(s['per_chain_cert_log10_U']), -12.09, 5e-3),
    ('E1 first cert grid', s['fp_first_certified_lam'][0], 0.522, 5e-4),
    ('E1 greedy evals', s['greedy_ell_evaluations'][0], 80, 0),
    ('E1 brute diff < 2e-15', e1['enumeration']['brute_max_abs_diff'] < 2e-15, True, 0),
    ('E1 validation TV', e1['validation']['unrestricted']['TV_k'], 0.0016, 5e-5),
    ('E1 finite-run bias FC', ex['expected_twophase']['finite_run_bias_FC_at_1'], 3.6e-11, 1e-12),
    ('E2 VS greedy', e2s['vs_strong_by_candidate']['greedy'], [0, 24], 0),
    ('E2 VS lasso', e2s['vs_strong_by_candidate']['lasso_backward'], [17, 24], 0),
    ('E2 VS full', e2s['vs_strong_by_candidate']['backward_full'], [22, 23], 0),
    ('E2 VS best visited', e2s['vs_strong_by_candidate']['best_visited'], [9, 24], 0),
    ('E2 VS selected', e2s['vs_strong_by_candidate']['selected (best log posterior)'], [23, 24], 0),
    ('E2 decoy20_s3 fp err', [x for x in e2s['vs_selected_not_certified'] if x['instance'] == 'decoy20_s3'][0]['fp_true_error'], -0.64, 5e-3),
    ('E2 prot cached', e2s['protein_pairs_by_witness']['cached graph-only witness'][:2], [12, 16], 0),
    ('E2 prot +1', e2s['protein_pairs_by_witness']['cached witness + 1 random transpositions'][:2], [10, 11], 0),
    ('E2 prot +2', e2s['protein_pairs_by_witness']['cached witness + 2 random transpositions'][:2], [4, 6], 0),
    ('E2 prot +5', e2s['protein_pairs_by_witness']['cached witness + 5 random transpositions'][:2], [0, 0], 0),
    ('E2 prot pi_true', e2s['protein_pairs_by_witness']['known alignment pi_true (evaluation only)'][:2], [12, 16], 0),
    ('E2 S_true==S_w', e2s['protein_pairs_S_true_equals_S_w'], 21, 0),
    ('E2 margin median', e2s['protein_min_seed_margin_nats']['median'], 5.1, 0.05),
    ('E2 drop median', e2s['protein_score_drop_one_transposition']['median'], 10.5, 0),
    ('E2 own best eq', e2s['protein_runs_own_best_state']['runs_where_own_best_equals_S_w'], 43, 0),
    ('E2 own best cert', e2s['protein_runs_own_best_state']['certified_runs_at_3'], 28, 0),
    ('E2 own best beta', e2s['protein_runs_own_best_state']['median_beta_first_visit_best'], 2.01, 0.005),
    ('E2 own best nucleated', e2s['protein_runs_own_best_state']['runs_nucleated_before_first_visit_best'], 42, 0),
    ('E2 own later', e2s['protein_runs_own_best_state']['own_best_so_far_first_cert_later_or_never'], 26, 0),
    ('E2 first cert cached', e2s['protein_runs_own_best_state']['median_first_cert_beta_cached'], 1.68, 0.005),
    ('E2 first cert own', e2s['protein_runs_own_best_state']['median_first_cert_beta_own'], 1.78, 0.005),
    ('E2 O.19 default s1', srch[('pscdb_O_19', 'default', 1)], 204, 0),
    ('E2 O.19 default s2', srch[('pscdb_O_19', 'default', 2)], 282, 0),
    ('E2 N.141 default', [srch[('pscdb_N_141', 'default', 1)], srch[('pscdb_N_141', 'default', 2)]], [394, 394], 0),
    ('E2 reduced reach S_w', sum(int(x['S'] >= x['S_w_cached']) for x in e2['part_b']['searches'] if x['budget'] != 'default'), 3, 0),
    ('E2 default reach S_w', sum(int(x['S'] >= x['S_w_cached']) for x in e2['part_b']['searches'] if x['budget'] == 'default'), 7, 0),
    ('E2 O.19 S_req', [round(r['S_req'], 1) for r in pairs['pscdb_O_19']['runs']], [279.8, 277.9], 0),
    ('E3 cells', sg['cells'], 56, 0),
    ('E3 disagree 0.5', sg['starts_disagree_by_more_than_0_5'], 53, 0),
    ('E3 disagree 0.2', sg['starts_disagree_by_more_than_0_2'], 56, 0),
    ('E3 both pass', sg['both_groups_pass_rhat_1_01_when_disagree_0_5'], 30, 0),
    ('E3 pool median', sg['err_equal_weight_pool_median'], 0.49, 5e-3),
    ('E3 2P median', sg['err_twophase_median'], 2.7e-5, 1e-6),
    ('E3 2P max', sg['err_twophase_max'], 0.035, 5e-4),
    ('E3 witness wrong below', by['-0.1']['err_witness_group_median'], 0.86, 5e-3),
    ('E3 random wrong +0.03', by['0.03']['err_random_group_median'], 0.90, 5e-3),
    ('E3 prot disagree', e3['protein_v1chains']['starts_disagree_by_more_than_0_5'], 45, 0),
    ('E3 prot both pass', e3['protein_v1chains']['both_groups_pass_rhat_1_01_when_disagree'], 1, 0),
    ('E3 O.19 MH-w', ref['pscdb_O_19']['mh_witness'], 0.93, 5e-3),
    ('E3 N.141 2P', ref['pscdb_N_141']['twophase'], 0.076, 5e-4),
]
bad = 0
for name, got, want, tol in checks:
    if isinstance(want, (list, bool)) or tol == 0:
        ok = got == want
    else:
        ok = abs(got - want) <= tol
    bad += not ok
    print('PASS' if ok else 'FAIL', name, got, want)
print(f'{len(checks) - bad}/{len(checks)} checks pass')
sys.exit(1 if bad else 0)
