# -*- coding: utf-8 -*-
"""M3 补跑：39 配置的 T2(按行KFold) / T3(按渣GroupKFold) pooled R2 与配对损失。

口径完全对齐 run_ladder_plant.py（22 配置版）与 interval_pipeline.py：
- T2 = KFold(5, shuffle, seed=42) 按行随机；T3 = GroupKFold(5)×2 repeat, group='group'
- R2 = r2_score on pooled OOF (与 Table S1 的 pooled R² 同口径)
- 学习器超参照抄 run_ladder_plant.py 的 mk_model()；SVR/MLP 照抄 res_common.make_models()
- 机理 B0-B3 用 interval_pipeline 全训练折版本；H1=Urbain残差+LGBM；H2=run_ladder_plant 的实现
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path('D:/高炉渣粘度预测/3_保留/analysis_v2/interval_data.csv')
OUTCSV = ROOT / 'outputs' / 'fullgrid39_T2T3.csv'
SEED, N_SPLITS, N_REPEAT = 42, 5, 2
INV_T_REF = 1000.0 / (1450 + 273.15)

data = pd.read_csv(DATA, encoding='utf-8-sig')
print('数据 %d 点 / %d 组 | 列 %s' % (len(data), data['group'].nunique(), list(data.columns)[:8]), flush=True)

SCHEMES = {
    'F1': ['SiO2', 'Al2O3', 'CaO', 'MgO', 'invT'],
    'F2': ['SiO2', 'Al2O3', 'CaO', 'MgO', 'R', 'R4', 'MgO_Al2O3', 'invT'],
    'F3': ['x_SiO2', 'x_Al2O3', 'x_CaO', 'x_MgO', 'Lambda', 'invT'],
}

def ttr(m):
    return TransformedTargetRegressor(regressor=m, transformer=StandardScaler())

def mk_model(name, seed):
    return {
        'Ridge': ttr(Pipeline([('sc', StandardScaler()), ('m', Ridge(alpha=1.0))])),
        'PLS': ttr(Pipeline([('sc', StandardScaler()), ('m', PLSRegression(n_components=3))])),
        'SVR': ttr(Pipeline([('sc', StandardScaler()), ('m', SVR(C=3.0, epsilon=0.1, gamma='scale'))])),
        'KNN': Pipeline([('sc', StandardScaler()), ('m', KNeighborsRegressor(n_neighbors=7, weights='distance'))]),
        'RF': RandomForestRegressor(n_estimators=400, max_features=0.5, random_state=seed, n_jobs=-1),
        'ExtraTrees': ExtraTreesRegressor(n_estimators=400, max_features=0.5, random_state=seed, n_jobs=-1),
        'HistGB': HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=seed),
        'XGBoost': xgb.XGBRegressor(n_estimators=400, learning_rate=0.06, max_depth=6, subsample=0.8,
                                    colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=-1, verbosity=0),
        'LightGBM': lgb.LGBMRegressor(n_estimators=400, learning_rate=0.06, num_leaves=31, subsample=0.8,
                                      colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbosity=-1),
        'CatBoost': CatBoostRegressor(iterations=400, learning_rate=0.06, depth=6, random_seed=seed,
                                      verbose=0, allow_writing_files=False),
        'MLP': ttr(Pipeline([('sc', StandardScaler()),
                             ('m', MLPRegressor(hidden_layer_sizes=(64,32), alpha=1e-3, max_iter=800,
                                                random_state=seed, early_stopping=True))])),
    }[name]

def predict_ml(name, scheme, trd, ted, y, seed):
    X = SCHEMES[scheme]
    m = mk_model(name, seed)
    m.fit(trd[X].values, y[trd.index] if False else trd['ln_eta'].values)
    return np.asarray(m.predict(ted[X].values)).ravel()

# ---- 机理基线（interval_pipeline.py 全训练折口径）----
def predict_mech(name, trd, ted):
    y = trd['ln_eta'].values
    if name == 'B0均值':
        return np.full(len(ted), float(y.mean()))
    if name == 'B1-Arrhenius':
        Xb = np.column_stack([np.ones(len(trd)), trd['invT'].values])
        cb, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        return cb[0] + cb[1] * ted['invT'].values
    # B2/B3 Urbain（全训练折，与 interval_pipeline 135-174 一致）
    lam_m, lam_s = trd['Lambda'].mean(), trd['Lambda'].std() + 1e-12
    r4_m, r4_s = trd['R4'].mean(), trd['R4'].std() + 1e-12
    def design(df):
        z = (df['Lambda'].values - lam_m) / lam_s
        u = (df['R4'].values - r4_m) / r4_s
        return np.column_stack([np.ones(len(df)), z, z**2]), np.column_stack([np.ones(len(df)), z, z**2, u, z*u])
    lnT_tr = np.log(trd['T_C'].values + 273.15)
    w_tr = trd['invT'].values - 0.2683
    yp = (y - lnT_tr + 11.6725) / w_tr
    X2, X3 = design(trd)
    r2m = Ridge(alpha=1.0).fit(X2, yp)
    r3m = Ridge(alpha=1.0).fit(X3, yp)
    ext = (name == 'B3-修正Urbain')
    _, Xq = design(ted)
    B = r3m.predict(Xq) if ext else r2m.predict(Xq[:, :3])
    return np.log(ted['T_C'].values + 273.15) - 11.6725 + B * (ted['invT'].values - 0.2683)

def fit_urb(trd):
    y = trd['ln_eta'].values
    Xb = np.column_stack([np.ones(len(trd)), trd['invT'].values])
    cb, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return lambda df: cb[0] + cb[1] * df['invT'].values

def predict_h1(trd, ted, seed):
    urb = fit_urb(trd)
    resid = trd['ln_eta'].values - urb(trd)
    feats = SCHEMES['F2']
    gbm = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31,
                            subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbosity=-1)
    gbm.fit(trd[feats], resid)
    return urb(ted) + gbm.predict(ted[feats])

def predict_h2(trd, ted, seed):
    feats = [c for c in SCHEMES['F2'] if c != 'invT']
    ka_rows = []
    for gk, g in trd.groupby('group'):
        liq = g.sort_values('T_C', ascending=False)
        if len(liq) >= 4:
            k, a = np.polyfit(liq['invT'] - INV_T_REF, liq['ln_eta'], 1)
            ka_rows.append((gk, k, a))
    ka = pd.DataFrame(ka_rows, columns=['group','k','a1450']).set_index('group')
    info_tr = data.drop_duplicates('group').set_index('group').loc[ka.index]
    mk = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=seed, n_jobs=-1, verbosity=-1)
    ma = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=seed+1, n_jobs=-1, verbosity=-1)
    mk.fit(info_tr[feats], ka['k']); ma.fit(info_tr[feats], ka['a1450'])
    info_te = data.drop_duplicates('group').set_index('group').loc[pd.unique(ted['group'])]
    kk = dict(zip(info_te.index, mk.predict(info_te[feats])))
    aa = dict(zip(info_te.index, ma.predict(info_te[feats])))
    return np.array([aa[g] + kk[g]*(it - INV_T_REF) for g, it in zip(ted['group'], ted['invT'])])

def group_folds(groups):
    uniq = pd.unique(groups)
    for rep in range(N_REPEAT):
        perm = np.random.RandomState(SEED + rep).permutation(uniq)
        rm = {g: i for i, g in enumerate(perm)}
        gi = np.array([rm[g] for g in groups])
        for tr, te in GroupKFold(n_splits=N_SPLITS).split(np.zeros(len(groups)), groups=gi):
            yield tr, te

def main():
    y_all = data['ln_eta'].values
    splits = {
        'T2': list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(data)))),
        'T3': list(group_folds(data['group'].values)),
    }
    tasks = []
    for lrn in ['Ridge','PLS','SVR','KNN','RF','ExtraTrees','HistGB','XGBoost','LightGBM','CatBoost','MLP']:
        for sc in ['F1','F2','F3']:
            tasks.append((f'{lrn}|{sc}', 'ml', lrn, sc))
    for nm in ['B0均值','B1-Arrhenius','B2-Urbain','B3-修正Urbain']:
        tasks.append((nm, 'mech', nm, None))
    tasks.append(('H1混合', 'h1', None, None))
    tasks.append(('H2混合', 'h2', None, None))
    print('任务数', len(tasks), flush=True)

    rows = []
    t0 = time.time()
    for name, kind, key, sc in tasks:
        rec = {'配置': name}
        oofs = {}
        for pname, sp in splits.items():
            oof = np.full(len(data), np.nan)
            for k, (tr, te) in enumerate(sp):
                trd, ted = data.iloc[tr], data.iloc[te]
                if kind == 'ml':
                    p = predict_ml(key, sc, trd, ted, y_all, SEED + k)
                elif kind == 'mech':
                    p = predict_mech(key, trd, ted)
                elif kind == 'h1':
                    p = predict_h1(trd, ted, SEED + k)
                else:
                    p = predict_h2(trd, ted, SEED + k)
                oof[te] = p
            oofs[pname] = oof
            rec[pname + '_R2'] = r2_score(y_all, oof)
        rec['损失'] = rec['T2_R2'] - rec['T3_R2']
        rows.append(rec)
        print('  %-22s T2=%+.4f T3=%+.4f loss=%.4f (%.0fs)' %
              (name, rec['T2_R2'], rec['T3_R2'], rec['损失'], time.time()-t0), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUTCSV, index=False, encoding='utf-8-sig')
    v = res['损失'].values
    print('\n%d 配置配对损失: median=%.4f IQR=[%.4f,%.4f] range=[%.4f,%.4f]' %
          (len(v), np.median(v), np.percentile(v,25), np.percentile(v,75), v.min(), v.max()), flush=True)
    print('已落盘', OUTCSV)

if __name__ == '__main__':
    main()
