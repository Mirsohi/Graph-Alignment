"""E1 figure: (a) overlap profiles of the toy; (b) Lambda(lambda): exact, witness floor, standard TI (5 seeds),
analytic trapped limit and two-phase TI (5 seeds).  Reads <dir>/e1_results.json, writes <dir>/../figures/e1_toy.{pdf,png}.
Usage: python e1_figure.py <E1 dir> <figure dir>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# the paper's figure style (v3/code/experiments/figstyle.py) and palette (r15_fig_takeaway.py), copied verbatim
TEXTWIDTH = 6.75
STYLE = {'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
         'legend.frameon': False, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif'}
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#7a5195']
plt.rcParams.update(STYLE)
plt.rcParams.update({'lines.linewidth': 1.2})

src, figdir = sys.argv[1], sys.argv[2]
os.makedirs(figdir, exist_ok=True)
r = json.load(open(os.path.join(src, 'e1_results.json')))
cfg, ex, meta = r['config'], r['exact'], r['meta']
d, k0 = cfg['d'], cfg['k0']
lc = ex['lam_c']

fig, ax = plt.subplots(1, 2, figsize=(0.94 * TEXTWIDTH, 1.75), gridspec_kw=dict(width_ratios=[1, 1.15]))

# (a) overlap profiles log p_k = log mu_lambda(k(x) = k)
a = ax[0]
k = np.arange(d + 1)
a.axvspan(k0 - 0.5, d + 0.5, color='0.92', lw=0)
a.text(39.3, -38, r'$C$', ha='center', fontsize=7)
a.text(33.5, -1.5, r'$D$', ha='center', fontsize=7)
for (key, p), col, ls in zip(ex['profiles'].items(), (C[0], C[5], C[1]), ('-', '--', '-.')):
    lab = r'$\lambda=\lambda_c$' if abs(p['lam'] - lc) < 1e-9 else fr'$\lambda={p["lam"]:.1f}$'
    a.plot(k, p['log_p'], color=col, ls=ls, label=lab, marker='o', ms=1.6, mew=0)
a.set_ylim(-40, 2)
a.set_xlim(0, d + 0.5)
a.set_xlabel(r'overlap $k$ with the witness (agreeing bits)')
a.set_ylabel(r'$\log \mu_\lambda(k)$')
a.legend(loc='upper left', bbox_to_anchor=(0.50, 0.66), fontsize=6.5, handlelength=1.8, labelspacing=0.2, borderpad=0.1)
a.set_title('(a) overlap profiles', loc='left', fontsize=7.5)

# (b) Lambda along lambda
b = ax[1]
lams = np.array(meta['lams'])
lf = np.linspace(0, 1, 401)
Lam = np.array(meta['Lambda_exact_grid'])
fl = np.array(meta['floor_grid'])
b.plot(lams, Lam, color='k', lw=2.2, alpha=0.35, label=r'exact $\Lambda$')
b.plot(lf, cfg['a'] * lf + ex['log_rho_w'], color=C[2], ls=':', lw=1.3, label='witness floor')
for i, run in enumerate(r['runs']):
    fp = np.array(run['fp']['Lambda_hat'])
    b.plot(lams, fp, color=C[1], lw=0.8, alpha=0.9, label='standard TI (5 seeds)' if i == 0 else None)
    b.plot(lams, run['twophase']['Lambda_hat'], color=C[0], ls='--', lw=0.8, alpha=0.9,
           label='two-phase TI (5 seeds)' if i == 0 else None)
fp0 = np.array(r['runs'][0]['fp']['Lambda_hat'])
b.fill_between(lams, fp0, fl, where=fl > fp0, color=C[1], alpha=0.15, lw=0, label='certified deficit')
b.axvline(lc, color='0.5', lw=0.6, ls=(0, (1, 2)))
b.text(lc - 0.012, 4.0, r'$\lambda_c$', ha='right', fontsize=7, color='0.35')
b.set_xlim(0, 1)
b.set_ylim(-2, 30)
b.set_xlabel(r'$\lambda$')
b.set_ylabel(r'$\Lambda(\lambda)$ (nats)')
b.legend(loc='upper left', fontsize=6.3, handlelength=1.8, labelspacing=0.15, borderpad=0.1)
b.set_title('(b) log normaliser along the path', loc='left', fontsize=7.5)

fig.tight_layout(pad=0.3, w_pad=1.2)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(figdir, f'e1_toy.{ext}'), dpi=300 if ext == 'png' else None)
print('wrote', os.path.join(figdir, 'e1_toy.pdf'))
