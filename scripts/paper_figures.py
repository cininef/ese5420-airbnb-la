"""Figures 1-3 of the paper, written to figures/.
fig_acs_gain.png  paired ACS gains in nested CV and on the test set (cv_acs_gains.json, test_diagnostics.json).
fig_eda.png   training hosts only: (a) log price by room type, (b) tract median income vs tract mean log price.
fig_test.png  test RMSE of the locked models with host-bootstrap 95% CIs, all test hosts and without the
              influential host (reports/analysis_complete/test_diagnostics.json, from analysis_complete.py).
"""
from pathlib import Path
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_split

OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
INK, ACCENT, MUTED = '#5f6b7a', '#2a6fdb', '#b8c0ca'
plt.rcParams.update({'font.size': 8})


def clean(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


S = load_split()
tr, y = S['train'].copy(), S['y']
tr['logp'] = y
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=200)
order = tr.room_type.value_counts().index.tolist()
ax[0].boxplot([tr.logp[tr.room_type == r] for r in order], orientation='horizontal', showfliers=False, widths=0.6,
              medianprops=dict(color=ACCENT))
ax[0].set_yticks(range(1, len(order) + 1), [f'{r}\n(n={int((tr.room_type == r).sum()):,})' for r in order])
ax[0].set_xlabel('log(nightly price in USD)'); ax[0].set_title('(a) Price by room type', loc='left')
t = tr[tr.room_type == 'Entire home/apt'].groupby('GEOID').agg(inc=('tract_median_household_income', 'first'),
                                                             lp=('logp', 'mean'), n=('logp', 'size'))
t = t[t.n >= 5]
r = np.corrcoef(np.log(t.inc), t.lp)[0, 1]
ax[1].scatter(t.inc / 1000, t.lp, s=4, alpha=0.4, color=INK, lw=0)
ax[1].set_xscale('log'); ax[1].set_xticks([25, 50, 100, 200], ['25', '50', '100', '200']); ax[1].minorticks_off()
ax[1].set_xlabel('tract median household income ($1,000, log scale)'); ax[1].set_ylabel('tract mean of log(price in USD)')
ax[1].set_title('(b) Entire homes, by tract', loc='left')
ax[1].text(0.03, 0.95, f'{len(t):,} tracts, r = {r:.2f}', transform=ax[1].transAxes, va='top', fontsize=7.5)
for a in ax:
    clean(a)
fig.tight_layout(); fig.savefig(OUT / 'fig_eda.png')
print('eda r =', round(r, 3), 'tracts', len(t))

res = ROOT / 'reports/analysis_complete/test_diagnostics.json'
if res.exists():
    D = json.loads(res.read_text())
    names = ['room_type_mean', 'ridge_no_acs', 'ridge_acs', 'knn_no_acs', 'knn_acs', 'rf_no_acs', 'rf_acs']
    labels = ['Room-type mean', 'Ridge', 'Ridge + ACS', 'kNN', 'kNN + ACS', 'Random forest', 'Random forest + ACS']
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=200)
    for j, (part, c, off, lab) in enumerate([('all_hosts', INK, 0.17, 'all 3,510 test hosts'),
                                             ('without_influential_host', ACCENT, -0.17, 'without the influential host')]):
        R = D[part]['rmse']
        for i, n in enumerate(names):
            lo, hi = R[n]['ci95']; yy = len(names) - 1 - i + off
            ax.plot([lo, hi], [yy, yy], color=c, lw=2, solid_capstyle='round')
            ax.plot(R[n]['value'], yy, 'o', color=c, ms=5, mec='white', mew=1, label=lab if i == 0 else None)
            ax.text(hi + 0.006, yy, f"{R[n]['value']:.3f}", va='center', fontsize=6.5, color=c)
    ax.set_yticks(range(len(names)), labels[::-1]); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Test RMSE of log price (one scoring of the locked models); lines: host-bootstrap 95% CI')
    ax.set_xlim(0.36, 0.9); ax.legend(frameon=False, loc='lower right', fontsize=7)
    ax.grid(axis='x', color='#e3e6ea', lw=0.8); ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / 'fig_test.png')
    print('test figure written')

# fig_acs_gain.png: paired ACS gains (RMSE without ACS - with ACS), nested CV on training hosts and the test set.
cvp, tp = ROOT / 'reports/analysis_complete/cv_acs_gains.json', ROOT / 'reports/analysis_complete/test_diagnostics.json'
if cvp.exists() and tp.exists():
    CV = json.loads(cvp.read_text())['acs_gain']
    TE = json.loads(tp.read_text())['all_hosts']['acs_gain_rmse']
    fams, labs = ['ridge', 'knn', 'rf'], ['Ridge', 'kNN', 'Random forest']
    fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=200)
    for src, c, off, lab in [(CV, INK, 0.13, 'nested CV, training hosts (30,097 listings)'),
                             (TE, ACCENT, -0.13, 'test set, scored once (6,942 listings)')]:
        for i, f in enumerate(fams):
            v, (lo, hi) = src[f]['value'], src[f]['ci95']; yy = len(fams) - 1 - i + off
            ax.plot([lo, hi], [yy, yy], color=c, lw=2, solid_capstyle='round')
            ax.plot(v, yy, 'o', color=c, ms=5.5, mec='white', mew=1, label=lab if i == 0 else None)
            ax.text(hi + 0.0008, yy, f'{(v if abs(v) >= 5e-4 else 0.0):.3f}', va='center', fontsize=6.5, color=c)
    ax.axvline(0, color='#333', lw=0.8)
    ax.set_yticks(range(3), labs[::-1]); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('ACS gain = RMSE without ACS $-$ RMSE with ACS (log price); lines: paired host-bootstrap 95% CI')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5)
    ax.grid(axis='x', color='#e3e6ea', lw=0.8); ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / 'fig_acs_gain.png')
    print('ACS gain figure written')
