"""Baseline checkpoint (9 Nov 2026): room-type mean and ridge, with/without ACS.

- Freezes a 20% host-grouped test split (seed 5420); the test set is NOT scored here.
- On the 80% training hosts: host-grouped 5-fold CV. Imputation, scaling and
  one-hot encoding are fitted inside each training fold (sklearn Pipeline).
- Ridge lambda chosen from a log-spaced grid by the same folds.
- Error bars: SE across folds, and a host-cluster bootstrap of the out-of-fold
  RMSE (paired: same resampled hosts for both models when taking differences).
Run: .venv/bin/python scripts/baseline_checkpoint.py
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge, LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SEED, ROOT, NUM_BASE, ACS, load_split, preprocessor, cv_oof, host_bootstrap

OUT = ROOT / 'reports/baseline_checkpoint'
OUT.mkdir(parents=True, exist_ok=True)

S = load_split()
df, train, y, groups, folds, te_idx = S['df'], S['train'], S['y'], S['groups'], S['folds'], S['te_idx']
pd.DataFrame({'host_group': np.sort(df.host_group.iloc[te_idx].unique())}).to_csv(OUT / 'test_hosts.csv', index=False)

def ridge_pipe(num):
    return make_pipeline(preprocessor(num), Ridge())

room_mean = make_pipeline(ColumnTransformer([('rt', OneHotEncoder(handle_unknown='ignore'), ['room_type'])]),
                          LinearRegression())  # = mean log price per room type (training fold)

ALPHAS = np.logspace(-3, 4, 15)
results, oof = {}, {}

def evaluate(name, model, grid=None):
    if grid is not None:
        gs = GridSearchCV(model, grid, cv=folds, scoring='neg_root_mean_squared_error')
        gs.fit(train, y)
        model, chosen = gs.best_estimator_, gs.best_params_
        curve = {f'{a:.4g}': float(-m) for a, m in zip(grid['ridge__alpha'], gs.cv_results_['mean_test_score'])}
    else:
        chosen, curve = None, None
    pred, fold_rmse = cv_oof(model, train, y, folds)
    oof[name] = pred
    results[name] = {'chosen': chosen, 'fold_rmse': fold_rmse, 'mean': float(np.mean(fold_rmse)),
                     'se': float(np.std(fold_rmse, ddof=1) / np.sqrt(len(fold_rmse))), 'cv_curve': curve}

evaluate('room_type_mean', room_mean)
evaluate('ridge_no_acs', ridge_pipe(NUM_BASE), {'ridge__alpha': ALPHAS})
evaluate('ridge_acs', ridge_pipe(NUM_BASE + ACS), {'ridge__alpha': ALPHAS})

# ---- Host-cluster bootstrap on out-of-fold predictions (paired) -------------
B = 2000
pooled, boot = host_bootstrap(oof, y, groups, B=B)
uh = np.unique(groups)
for k in oof:
    results[k]['oof_rmse'] = pooled[k]
    results[k]['boot95'] = [float(x) for x in np.percentile(boot[k], [2.5, 97.5])]
d = boot['ridge_no_acs'] - boot['ridge_acs']
results['acs_gain_ridge'] = {'oof_diff': results['ridge_no_acs']['oof_rmse'] - results['ridge_acs']['oof_rmse'],
                             'boot95': [float(x) for x in np.percentile(d, [2.5, 97.5])]}
d2 = boot['room_type_mean'] - boot['ridge_acs']
results['ridge_acs_vs_room_mean'] = {'oof_diff': results['room_type_mean']['oof_rmse'] - results['ridge_acs']['oof_rmse'],
                                     'boot95': [float(x) for x in np.percentile(d2, [2.5, 97.5])]}

np.savez(OUT / 'oof_and_bootstrap.npz', y=y, groups=groups, fold_id=np.concatenate([np.full(len(va), i) for i, (_, va) in enumerate(folds)])[np.argsort(np.concatenate([va for _, va in folds]))],
         **{f'oof_{k}': v for k, v in oof.items()}, **{f'boot_{k}': v for k, v in boot.items()})

meta = {'seed': SEED, 'n_total': len(df), 'n_train': len(train), 'n_test_frozen': len(te_idx),
        'hosts_train': int(len(uh)), 'hosts_test': int(df.host_group.iloc[te_idx].nunique()),
        'alpha_grid': [float(a) for a in ALPHAS], 'bootstrap_reps': B,
        'y_sd_train': float(y.std()), 'fold_sizes': [int(len(va)) for _, va in folds]}
(OUT / 'results.json').write_text(json.dumps({'meta': meta, 'results': results}, indent=2))
print(json.dumps({'meta': meta, 'results': results}, indent=2))

# ---- Figure: key figure v1 ---------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
labels = {'room_type_mean': 'Room-type mean', 'ridge_no_acs': 'Ridge, property + location',
          'ridge_acs': 'Ridge, + ACS income & education'}
fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
keys = list(labels)[::-1]
for i, k in enumerate(keys):
    r = results[k]; lo, hi = r['boot95']
    c = '#2a6fdb' if k == 'ridge_acs' else '#5f6b7a'
    ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle='round')
    ax.plot(r['oof_rmse'], i, 'o', color=c, ms=8, mec='white', mew=2)
    ax.text(hi + 0.004, i, f"{r['oof_rmse']:.3f}  [{lo:.3f}, {hi:.3f}]", va='center', fontsize=8, color='#333')
ax.set_yticks(range(len(keys)), [labels[k] for k in keys], fontsize=9)
ax.set_xlabel('Out-of-fold RMSE of log price (host-grouped 5-fold CV, 80% training hosts)', fontsize=8)
xmin = min(results[k]['boot95'][0] for k in keys); xmax = max(results[k]['boot95'][1] for k in keys)
ax.set_xlim(xmin - 0.02, xmax + 0.12); ax.set_ylim(-0.6, len(keys) - 0.4)
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.grid(axis='x', color='#e3e6ea', lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
g = results['acs_gain_ridge']
ax.set_title(f"ACS lowers ridge RMSE by {g['oof_diff']:.3f} (paired bootstrap 95% CI "
             f"[{g['boot95'][0]:.3f}, {g['boot95'][1]:.3f}])", fontsize=8.5, loc='left')
fig.tight_layout(); fig.savefig(OUT / 'baseline.png')
