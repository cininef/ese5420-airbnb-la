"""Analysis Complete: the checks requested in the draft feedback (24 Nov 2026). Owner: Chengyun.

No model is re-tuned. Settings are the ones Hazel locked in notebook 02 before the one-time test run.

  test   Test-set diagnostics from the locked models: RMSE and MAE of log price with host-bootstrap
         95% CIs, dollar MAE, the influential-host sensitivity check (with and without the host that
         carries the largest share of ridge+ACS squared error), and errors by room type.
         The locked fits are deterministic (fixed seed): room-type mean, ridge and kNN reproduce notebook 02's
         test RMSEs to 1e-4; the forest reproduces to ~2e-4 (scikit-learn version), asserted below 1e-3.
  tract  Fold spread (mean +/- SE) of the tract-grouped and host-purged tract checks, locked settings.
  nocoord  Random forest with ACS but without latitude/longitude, same nested host CV as notebook 02
         (outer: the 5 shared host folds; inner: 3 host-grouped folds), training hosts only.
         Compared, paired, with the same nested procedure for the forest with and without ACS.

  cvgain Paired CIs of the nested-CV ACS gains for ridge, kNN and the forest.

Run: .venv/bin/python scripts/analysis_complete.py test tract nocoord cvgain
Writes reports/analysis_complete/*.json|npz
"""
from pathlib import Path
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SEED, ROOT, NUM_BASE, ACS, load_split, preprocessor, cv_oof, host_bootstrap

OUT = ROOT / 'reports/analysis_complete'
OUT.mkdir(parents=True, exist_ok=True)
B = 2000
S = load_split()
train, y, groups, folds = S['train'], S['y'], S['groups'], S['folds']

# Locked settings and test RMSEs from notebook 02 (its one-time test run, 15 Nov 2026).
LOCK = {
    'room_type_mean': ('room_type_mean', ['room_type'], {}),
    'ridge_no_acs': ('ridge', NUM_BASE, {'ridge__alpha': float(np.logspace(-3, 4, 15)[7])}),
    'ridge_acs': ('ridge', NUM_BASE + ACS, {'ridge__alpha': float(np.logspace(-3, 4, 15)[7])}),
    'knn_no_acs': ('knn', NUM_BASE, {'kneighborsregressor__n_neighbors': 20, 'kneighborsregressor__weights': 'distance'}),
    'knn_acs': ('knn', NUM_BASE + ACS, {'kneighborsregressor__n_neighbors': 20, 'kneighborsregressor__weights': 'distance'}),
    'rf_no_acs': ('rf', NUM_BASE, {'randomforestregressor__max_features': 0.5, 'randomforestregressor__min_samples_leaf': 5}),
    'rf_acs': ('rf', NUM_BASE + ACS, {'randomforestregressor__max_features': 0.3, 'randomforestregressor__min_samples_leaf': 5}),
}
NB02_TEST_RMSE = {'room_type_mean': 0.7582, 'ridge_no_acs': 0.5293, 'ridge_acs': 0.5086, 'knn_no_acs': 0.4457,
                  'knn_acs': 0.4459, 'rf_no_acs': 0.4228, 'rf_acs': 0.4244}
NB02_TRACT_MEAN = {'ridge_no_acs': 0.4843, 'ridge_acs': 0.4595, 'knn_no_acs': 0.4469, 'knn_acs': 0.4445,
                   'rf_no_acs': 0.4242, 'rf_acs': 0.4283}
NB02_PURGED_MEAN = {'ridge_no_acs': 0.4884, 'ridge_acs': 0.4631, 'knn_no_acs': 0.4754, 'knn_acs': 0.4627,
                    'rf_no_acs': 0.4462, 'rf_acs': 0.4450}
# Hazel ran scikit-learn on her machine; forests with the same seed differ slightly across versions.
RF_TOL = 1e-3
RF_GRID = {'randomforestregressor__max_features': [0.3, 0.5, 1.0],
           'randomforestregressor__min_samples_leaf': [1, 5, 20]}


def make_model(family, features):  # identical to notebook 02
    if family == 'ridge':
        return make_pipeline(preprocessor(features), Ridge())
    if family == 'knn':
        return make_pipeline(preprocessor(features), KNeighborsRegressor(metric='minkowski', p=2, n_jobs=4))
    if family == 'rf':
        return make_pipeline(preprocessor(features, scale=False),
                             RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=4))
    if family == 'room_type_mean':
        return make_pipeline(ColumnTransformer([('rt', OneHotEncoder(handle_unknown='ignore'), ['room_type'])]),
                             LinearRegression())
    raise ValueError(family)


def locked(name):
    fam, feats, params = LOCK[name]
    return make_model(fam, feats).set_params(**params)


def ci(a):
    return [float(v) for v in np.percentile(a, [2.5, 97.5])]


def cluster_boot(err, grp, stat, B=B, seed=SEED):
    """Host-cluster bootstrap of a per-row error statistic. err: {name: per-row values}.
    stat='rmse' uses squared errors, 'mae' absolute errors. Same resampled hosts for every model (paired)."""
    rng = np.random.default_rng(seed)
    uh, inv = np.unique(grp, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uh))
    s = {k: np.bincount(inv, weights=v, minlength=len(uh)) for k, v in err.items()}
    boot = {k: np.empty(B) for k in err}
    for b in range(B):
        w = np.bincount(rng.integers(0, len(uh), len(uh)), minlength=len(uh))
        n = (w * cnt).sum()
        for k in err:
            m = (w * s[k]).sum() / n
            boot[k][b] = np.sqrt(m) if stat == 'rmse' else m
    point = {k: (np.sqrt(v.mean()) if stat == 'rmse' else v.mean()) for k, v in err.items()}
    return {k: float(v) for k, v in point.items()}, boot


def summarize(pred, yt, grp, price):
    """RMSE / MAE of log price with host-bootstrap CIs, paired ACS gains, dollar MAE."""
    sq = {k: (p - yt) ** 2 for k, p in pred.items()}
    ab = {k: np.abs(p - yt) for k, p in pred.items()}
    usd = {k: np.abs(np.exp(p) - price) for k, p in pred.items()}
    out = {}
    for stat, err in [('rmse', sq), ('mae', ab), ('mae_usd', usd)]:
        pt, bt = cluster_boot(err, grp, 'rmse' if stat == 'rmse' else 'mae')
        out[stat] = {k: {'value': pt[k], 'ci95': ci(bt[k])} for k in pred}
        out[f'acs_gain_{stat}'] = {f: {'value': pt[f'{f}_no_acs'] - pt[f'{f}_acs'],
                                       'ci95': ci(bt[f'{f}_no_acs'] - bt[f'{f}_acs'])}
                                   for f in ['ridge', 'knn', 'rf']}
        out[f'rf_vs_knn_no_acs_{stat}'] = {'value': pt['knn_no_acs'] - pt['rf_no_acs'],
                                           'ci95': ci(bt['knn_no_acs'] - bt['rf_no_acs'])}
    return out


def stage_test():
    df, te = S['df'], S['te_idx']
    xt, yt = df.iloc[te], S['y_all'][te]
    grp, price = xt.host_group.to_numpy(), xt.listed_price.to_numpy()
    pred = {}
    for name in LOCK:
        pred[name] = locked(name).fit(train, y).predict(xt)
        r = float(np.sqrt(np.mean((pred[name] - yt) ** 2)))
        print(f'test {name}: {r:.6f} (notebook 02: {NB02_TEST_RMSE[name]})', flush=True)
        # ridge/kNN/room-type mean reproduce exactly; the forest differs by ~2e-4 (sklearn version), see RF_TOL
        assert abs(r - NB02_TEST_RMSE[name]) < (RF_TOL if name.startswith('rf') else 1e-4), 'does not reproduce notebook 02'
    np.savez_compressed(OUT / 'test_predictions.npz', y=yt, groups=grp, price=price,
                        room_type=xt.room_type.to_numpy(), **{f'pred_{k}': v for k, v in pred.items()})

    # Influential host: largest share of ridge+ACS squared test error (identified as in notebook 02).
    uh, inv = np.unique(grp, return_inverse=True)
    shares = {k: np.bincount(inv, weights=(p - yt) ** 2) / ((p - yt) ** 2).sum() for k, p in pred.items()}
    h = uh[np.argmax(shares['ridge_acs'])]
    keep = grp != h
    host_info = {'n_listings': int((~keep).sum()), 'room_types': sorted(set(xt.room_type[~keep])),
                 'price_range_usd': [float(price[~keep].min()), float(price[~keep].max())],
                 'share_of_squared_error': {k: float(v[np.searchsorted(uh, h)]) for k, v in shares.items()},
                 'mean_abs_log_error': {k: float(np.abs(p - yt)[~keep].mean()) for k, p in pred.items()}}
    res = {'all_hosts': summarize(pred, yt, grp, price),
           'without_influential_host': summarize({k: v[keep] for k, v in pred.items()}, yt[keep], grp[keep], price[keep]),
           'influential_host': host_info,
           'n_test': int(len(yt)), 'n_test_hosts': int(len(uh))}
    by_room = []
    for rt in sorted(set(xt.room_type)):
        m = (xt.room_type == rt).to_numpy()
        row = {'room_type': rt, 'n': int(m.sum())}
        for k, p in pred.items():
            row[f'rmse_{k}'] = float(np.sqrt(np.mean((p[m] - yt[m]) ** 2)))
            row[f'mae_usd_{k}'] = float(np.mean(np.abs(np.exp(p[m]) - price[m])))
        mk = m & keep  # same breakdown without the influential host
        row['n_without_influential_host'] = int(mk.sum())
        for k, p in pred.items():
            row[f'rmse_{k}_without_influential_host'] = float(np.sqrt(np.mean((p[mk] - yt[mk]) ** 2)))
        by_room.append(row)
    res['by_room_type'] = by_room
    (OUT / 'test_diagnostics.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({'influential_host': host_info}, indent=1))


def stage_tract():
    tract_folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(train, y, train.GEOID))
    purged = []
    for tr, va in tract_folds:
        keep = ~np.isin(groups[tr], np.unique(groups[va]))
        purged.append((tr[keep], va))
    res = {}
    for label, fl, ref in [('tract', tract_folds, NB02_TRACT_MEAN), ('tract_host_purged', purged, NB02_PURGED_MEAN)]:
        res[label] = {}
        for name in ref:
            _, sc = cv_oof(locked(name), train, y, fl)
            m, se = float(np.mean(sc)), float(np.std(sc, ddof=1) / np.sqrt(5))
            print(f'{label} {name}: {m:.4f} +/- {se:.4f} (notebook 02: {ref[name]})', flush=True)
            assert abs(m - ref[name]) < (RF_TOL if name.startswith('rf') else 1e-4), 'does not reproduce notebook 02'
            res[label][name] = {'fold_rmse': sc, 'mean': m, 'se': se}
    (OUT / 'tract_spread.json').write_text(json.dumps(res, indent=2))


GRIDS = {'rf': RF_GRID, 'ridge': {'ridge__alpha': [float(a) for a in np.logspace(-3, 4, 15)]},
         'knn': {'kneighborsregressor__n_neighbors': [5, 10, 20, 40, 80, 160],
                 'kneighborsregressor__weights': ['uniform', 'distance']}}


def nested_oof(features, tag, family='rf'):  # same procedure as notebook 02's nested_oof
    pred, sel = np.full(len(y), np.nan), []
    for i, (tr, va) in enumerate(folds):
        inner = list(GroupKFold(3, shuffle=True, random_state=SEED).split(train.iloc[tr], y[tr], groups[tr]))
        gs = GridSearchCV(make_model(family, features), GRIDS[family], cv=inner, scoring='neg_root_mean_squared_error',
                          n_jobs=1, refit=True, error_score='raise').fit(train.iloc[tr], y[tr])
        pred[va] = gs.best_estimator_.predict(train.iloc[va])
        sel.append({'fold': i + 1, 'params': gs.best_params_,
                    'rmse': float(np.sqrt(np.mean((pred[va] - y[va]) ** 2)))})
        print(f'nested {tag} fold {i + 1}: {sel[-1]}', flush=True)
    return pred, sel


def stage_nocoord():
    no_xy = [c for c in NUM_BASE if c not in ('latitude', 'longitude')]
    runs = {'rf_no_acs': NUM_BASE, 'rf_acs': NUM_BASE + ACS, 'rf_acs_no_coords': no_xy + ACS,
            'rf_no_acs_no_coords': no_xy}
    oof, info = {}, {}
    for name, feats in runs.items():
        t0 = time.time()
        oof[name], sel = nested_oof(feats, name)
        sc = [s['rmse'] for s in sel]
        info[name] = {'features': feats, 'outer_folds': sel, 'mean': float(np.mean(sc)),
                      'se': float(np.std(sc, ddof=1) / np.sqrt(5)), 'minutes': (time.time() - t0) / 60}
        print(name, round(info[name]['mean'], 4), round(info[name]['se'], 4), flush=True)
    pooled, boot = host_bootstrap(oof, y, groups, B=B)
    pairs = {f'{a}_minus_{b}': {'value': pooled[a] - pooled[b], 'ci95': ci(boot[a] - boot[b])}
             for a, b in [('rf_acs_no_coords', 'rf_acs'), ('rf_acs_no_coords', 'rf_no_acs'),
                          ('rf_no_acs_no_coords', 'rf_acs_no_coords'), ('rf_no_acs', 'rf_acs')]}
    for k in oof:
        info[k]['pooled'] = pooled[k]
        info[k]['pooled_ci95'] = ci(boot[k])
    (OUT / 'no_coords_cv.json').write_text(json.dumps({'models': info, 'paired': pairs}, indent=2))
    np.savez_compressed(OUT / 'no_coords_oof.npz', y=y, groups=groups, **{f'oof_{k}': v for k, v in oof.items()})
    print(json.dumps(pairs, indent=1))


def stage_cvgain():
    """Paired host-bootstrap CIs for the nested-CV ACS gains of ridge and kNN (the forest's is in no_coords_cv.json)."""
    oof, info = {}, {}
    for fam in ['ridge', 'knn']:
        for tag, feats in [('no_acs', NUM_BASE), ('acs', NUM_BASE + ACS)]:
            name = f'{fam}_{tag}'
            oof[name], sel = nested_oof(feats, name, fam)
            sc = [x['rmse'] for x in sel]
            info[name] = {'outer_folds': sel, 'mean': float(np.mean(sc)), 'se': float(np.std(sc, ddof=1) / np.sqrt(5))}
    z = np.load(OUT / 'no_coords_oof.npz')
    oof['rf_no_acs'], oof['rf_acs'] = z['oof_rf_no_acs'], z['oof_rf_acs']
    pooled, boot = host_bootstrap(oof, y, groups, B=B)
    gains = {f: {'value': pooled[f'{f}_no_acs'] - pooled[f'{f}_acs'], 'ci95': ci(boot[f'{f}_no_acs'] - boot[f'{f}_acs'])}
             for f in ['ridge', 'knn', 'rf']}
    (OUT / 'cv_acs_gains.json').write_text(json.dumps({'models': info, 'pooled': pooled, 'acs_gain': gains}, indent=2))
    print(json.dumps({'means': {k: round(v['mean'], 4) for k, v in info.items()}, 'acs_gain': gains}, indent=1))


def stage_gaindiff():
    """Paired test-set difference between ACS gains (ridge minus forest, ridge minus kNN), from the saved
    locked predictions in test_predictions.npz: nothing is refitted. Same host draws as stage_test."""
    z = np.load(OUT / 'test_predictions.npz', allow_pickle=True)
    yt, grp = z['y'], z['groups']
    sq = {k[5:]: (z[k] - yt) ** 2 for k in z.files if k.startswith('pred_')}
    pt, bt = cluster_boot(sq, grp, 'rmse')
    gain = {f: (pt[f'{f}_no_acs'] - pt[f'{f}_acs'], bt[f'{f}_no_acs'] - bt[f'{f}_acs']) for f in ['ridge', 'knn', 'rf']}
    out = {f'ridge_minus_{o}': {'value': gain['ridge'][0] - gain[o][0], 'ci95': ci(gain['ridge'][1] - gain[o][1])}
           for o in ['rf', 'knn']}
    (OUT / 'test_gain_differences.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def stage_cvdiff():
    """Fold-paired CV differences between neighbouring models (without ACS), from the saved outer-fold
    RMSEs of the nested run (cv_acs_gains.json, no_coords_cv.json) and the baseline checkpoint's room-type
    mean on the same five host folds: nothing is refitted. Mean of the five fold differences +- SE (SD/sqrt 5)."""
    fold = {k: [x['rmse'] for x in v['outer_folds']] for f in ['cv_acs_gains.json', 'no_coords_cv.json']
            for k, v in json.loads((OUT / f).read_text())['models'].items()}
    fold['room_type_mean'] = json.loads((ROOT / 'reports' / 'baseline_checkpoint' / 'results.json')
                                        .read_text())['results']['room_type_mean']['fold_rmse']
    out = {}
    for a, b in [('room_type_mean', 'ridge_no_acs'), ('ridge_no_acs', 'knn_no_acs'), ('knn_no_acs', 'rf_no_acs')]:
        d = np.asarray(fold[a]) - np.asarray(fold[b])
        out[f'{a}_minus_{b}'] = {'fold_diff': d.tolist(), 'mean': float(d.mean()),
                                 'se': float(d.std(ddof=1) / np.sqrt(len(d)))}
    (OUT / 'cv_model_differences.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (round(v['mean'], 4), round(v['se'], 4)) for k, v in out.items()}, indent=1))


if __name__ == '__main__':
    for stage in sys.argv[1:] or ['test', 'tract', 'nocoord']:
        {'test': stage_test, 'tract': stage_tract, 'nocoord': stage_nocoord, 'cvgain': stage_cvgain, 'gaindiff': stage_gaindiff,
         'cvdiff': stage_cvdiff}[stage]()
