"""Paired inference, connectedness decomposition, diagnostic tables, and figures.

Consumes in-memory forecast artifacts from the core connectedness forecasting
notebook without changing fitted forecasts or hyperparameter selection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm

try:
    import statsmodels.api as sm
except ImportError:
    sm = None


def tci(s):
    s = np.asarray(s, dtype=float)
    return 100.0 * (s.sum(axis=(-2,-1)) - np.trace(s, axis1=-2,axis2=-1)) / s.shape[-1]


def connectedness(s):
    s = np.asarray(s, dtype=float)
    x = s.copy()
    idx = np.arange(s.shape[-1])
    x[...,idx,idx] = 0
    f = x.sum(-1)
    to = x.sum(-2)
    return f, to, to - f


def _as_matrices(a, expected_len=None):
    a = np.asarray(a, dtype=float)
    if a.ndim != 3 or a.shape[1] != a.shape[2]:
        raise ValueError('Expected [n_origins,n_assets,n_assets]')
    if expected_len is not None and a.shape[0] != expected_len:
        raise ValueError('Inconsistent number of forecast origins')
    if not np.all(np.isfinite(a)):
        raise ValueError('Non-finite connectedness matrix')
    return a


def validate_matrices(s, atol=1e-6):
    a = _as_matrices(s)
    if np.any(a < -atol) or np.any(np.abs(a.sum(axis=-1) - 1.0) > atol):
        raise ValueError('Connectedness forecast is not a row-stochastic matrix')


def intensity_allocation(base, rr, eps=1e-12):
    """Orthogonally recombine own/others intensity and off-diagonal allocations.

    intensity_only: RR diagonal, SW0 conditional allocation.
    allocation_only: SW0 diagonal, RR conditional allocation.
    The output is row-stochastic when the inputs are.
    """
    base = _as_matrices(base)
    rr = _as_matrices(rr, len(base))
    validate_matrices(base)
    validate_matrices(rr)
    n = base.shape[-1]
    ix = np.arange(n)

    def conditional_offdiag(s):
        off = s.copy()
        off[...,ix,ix] = 0
        den = off.sum(axis=-1, keepdims=True)
        fallback = np.ones_like(off) / (n-1)
        fallback[...,ix,ix] = 0
        with np.errstate(divide='ignore', invalid='ignore'):
            weights = np.where(den > eps, off / np.maximum(den,eps), fallback)
        return weights

    wb = conditional_offdiag(base)
    wr = conditional_offdiag(rr)
    db = np.diagonal(base,axis1=-2,axis2=-1)
    dr = np.diagonal(rr,axis1=-2,axis2=-1)
    a = (1-dr)[...,None] * wb
    b = (1-db)[...,None] * wr
    a[...,ix,ix] = dr
    b[...,ix,ix] = db
    validate_matrices(a)
    validate_matrices(b)
    if not np.allclose(tci(a),tci(rr),atol=1e-8):
        raise AssertionError('Intensity-only TCI must equal RR TCI')
    if not np.allclose(tci(b),tci(base),atol=1e-8):
        raise AssertionError('Allocation-only TCI must equal SW0 TCI')
    if not np.allclose(connectedness(a)[0],connectedness(rr)[0],atol=1e-8):
        raise AssertionError('Intensity-only FROM must equal RR FROM')
    return a,b


def circular_block_bootstrap_mean_ci(d, block=168, replications=2000, seed=20260814):
    """Circular moving-block bootstrap, preserving an exact n-point sample length.

    Averages n//block whole sampled contiguous blocks and a final short block;
    random seeds independent from model fitting. Returns percentile CI for mean d.
    """
    d = np.asarray(d, float).ravel()
    if not len(d) or not np.isfinite(d).all():
        raise ValueError('Loss differential must be non-empty and finite')
    n = len(d)
    block = max(1, min(int(block),n))
    n_full, remainder = divmod(n,block)
    rng = np.random.default_rng(seed)

    def rolling_sum(length):
        if not length:
            return None
        extended = np.r_[d, d[:length-1]]
        cs = np.r_[0, extended.cumsum()]
        return cs[length:] - cs[:-length]

    full_sums = rolling_sum(block)
    batch_sums = np.zeros(replications)
    if n_full:
        # Keep peak memory small, including for the shortest block lengths.
        for start in range(0,replications,250):
            size = min(250,replications-start)
            starts = rng.integers(0,n,size=(size,n_full))
            batch_sums[start:start+size] = full_sums[starts].sum(axis=1)
    if remainder:
        tail_sums = rolling_sum(remainder)
        batch_sums += tail_sums[rng.integers(0,n,size=replications)]
    means = batch_sums / n
    return {'bootstrap_low':float(np.quantile(means,.025)),
            'bootstrap_high':float(np.quantile(means,.975)),
            'n':n,'block_length':block,'bootstrap_replications':int(replications)}


def hac_pvalue(d, lags=168):
    d = np.asarray(d,float).ravel()
    if sm is None:
        raise ImportError('statsmodels required for dependence-aware paired inference')
    m = sm.OLS(d, np.ones((len(d),1))).fit(cov_type='HAC',cov_kwds={'maxlags':min(lags,len(d)-1)})
    return {'hac_mean':float(m.params[0]),'hac_se':float(m.bse[0]),
            'hac_t':float(m.tvalues[0]), 'hac_p_two_sided':float(m.pvalues[0]),
            'hac_lags':min(lags,len(d)-1)}


def fdr_bh(p):
    p = np.asarray(p,float)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError('Requires one-dimensional finite p-values')
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1,len(p)+1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q,1)
    return out


def _mae(a,b):
    return float(np.mean(np.abs(a-b)))


def _point_metrics(fcast,actual,current):
    fcast=_as_matrices(fcast)
    actual=_as_matrices(actual,len(fcast))
    n=fcast.shape[-1]
    ix=np.arange(n)
    off=~np.eye(n,dtype=bool)
    ffrom,fto,fnet=connectedness(fcast)
    afrom,ato,anet=connectedness(actual)
    cfrom,cto,cnet=connectedness(current)
    def direction_acc(p,a,c):
        return float((np.sign(p-c)==np.sign(a-c)).mean())
    return {
        'tci_mae':_mae(tci(fcast),tci(actual)),
        'tci_rmse':float(np.sqrt(np.mean((tci(fcast)-tci(actual))**2))),
        'matrix_mae':_mae(fcast,actual),
        'diag_mae':_mae(fcast[...,ix,ix],actual[...,ix,ix]),
        'offdiag_mae':_mae(fcast[...,off],actual[...,off]),
        'from_mae':_mae(ffrom,afrom), 'to_mae':_mae(fto,ato),
        'net_mae':_mae(fnet,anet),
        'tci_dir_accuracy':direction_acc(tci(fcast),tci(actual),tci(current)),
        'from_dir_accuracy':direction_acc(ffrom,afrom,cfrom),
        'to_dir_accuracy':direction_acc(fto,ato,cto),
        'net_dir_accuracy':direction_acc(fnet,anet,cnet),
    }


def generate_figures(median_horizon,diag_df,output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    h=median_horizon.sort_values('q')
    fig,ax=plt.subplots(figsize=(9,5.0))
    ax.plot(h.q,h.ResidualRaw_skill_pct,marker='o',label='ResidualRaw ridge')
    ax.plot(h.q,h.scalar_median_skill_pct,marker='s',label='Training-median TCI correction')
    if 'constant_matrix_skill_pct' in h:
        ax.plot(h.q,h.constant_matrix_skill_pct,marker='^',label='Training-mean matrix correction')
    ax.axhline(0,color='gray',linewidth=.9)
    ax.set_xlabel('Connectedness forecast horizon q (hours)')
    ax.set_ylabel('Mean TCI MAE skill relative to SW0 (%)')
    ax.legend(fontsize=9)
    ax.set_title('Dynamic residual forecasting versus static calibration')
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(output/f'fig1_RR_vs_training_median.{ext}',dpi=180)
    plt.close(fig)

    if diag_df is not None and not diag_df.empty:
        p=diag_df[diag_df.model.isin(['SW0','ResidualRaw'])].copy()
        pv=p.pivot_table(index=['p','W','q'],columns='model',values=['diag_mae','offdiag_mae'])
        data=[]
        for q,v in pv.groupby(level='q'):
            try:
                diag=(100*(1-v[('diag_mae','ResidualRaw')]/v[('diag_mae','SW0')])).mean()
                off=(100*(1-v[('offdiag_mae','ResidualRaw')]/v[('offdiag_mae','SW0')])).mean()
                data.append((q,diag,off))
            except KeyError:
                continue
        if data:
            xx,yd,yo=np.asarray(data).T
            fig,ax=plt.subplots(figsize=(9,5))
            ax.plot(xx,yd,marker='o',label='Diagonal-entry MAE skill')
            ax.plot(xx,yo,marker='s',label='Off-diagonal-entry MAE skill')
            ax.axhline(0,color='gray',linewidth=.9)
            ax.set_xlabel('Connectedness forecast horizon q (hours)')
            ax.set_ylabel('Mean MAE skill relative to SW0 (%)')
            ax.set_title('Where matrix forecasting improvements occur')
            ax.legend()
            fig.tight_layout()
            for ext in ['png','pdf']:
                fig.savefig(output/f'fig2_diagonal_vs_offdiagonal.{ext}',dpi=180)
            plt.close(fig)


def run_diagnostics(artifacts,output_dir,bootstrap_replications=2000,selected_blocks=(72,168,336),
                    run_ablations=False,original_globals=None):
    """Generate evaluation diagnostics on saved in-memory core-run predictions.

    Return output inventory. Paired inference requires origin-level forecast errors.
    """
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    rows,paired,tail,diags,ablations=[],[],[],[],[]
    for (p,W,q,kind),art in sorted(artifacts.items()):
        if kind != 'residual':
            continue
        actual=_as_matrices(art['actual_test'])
        sw=_as_matrices(art['sw0_test'],len(actual))
        rr=_as_matrices(art['predictions']['ResidualRaw'],len(actual))
        current=_as_matrices(art['current_test'],len(actual))
        origins=np.asarray(art['test_origins'],int)
        if not np.all(np.diff(origins)==1):
            raise ValueError('HAC and block bootstrap require contiguous hourly test origins; run in publication mode')
        train=_as_matrices(art['actual_train'])
        sw_train=_as_matrices(art['sw0_train'],len(train))
        med=float(np.median(tci(train)-tci(sw_train)))
        median_tci=tci(sw)+med
        pred_rr=tci(rr)
        true=tci(actual)
        sw_tci=tci(sw)
        d=np.abs(median_tci-true)-np.abs(pred_rr-true)
        rec={'p':p,'W':W,'q':q,'n_test':len(true),'RR_tci_mae':_mae(pred_rr,true),
             'median_tci_mae':_mae(median_tci,true),
             'SW0_tci_mae':_mae(sw_tci,true),'train_median_correction':med,
             'RR_vs_median_skill_pct':100*(1-_mae(pred_rr,true)/_mae(median_tci,true)),
             'mean_loss_advantage':float(d.mean())}
        rec.update(hac_pvalue(d,168))
        # The primary 168h interval + predefined block-length sensitivities.
        for block in selected_blocks:
            ci=circular_block_bootstrap_mean_ci(d,block,bootstrap_replications,
                seed=20260814 + int(p)*10000+int(W)*10+int(q)+int(block))
            rec[f'bootstrap_{block}_low']=ci['bootstrap_low']
            rec[f'bootstrap_{block}_high']=ci['bootstrap_high']
        paired.append(rec)

        intensity,allocation=intensity_allocation(sw,rr)
        for model,pred in [('SW0',sw),('ResidualRaw',rr),
                           ('IntensityOnly',intensity),('AllocationOnly',allocation)]:
            stats=_point_metrics(pred,actual,current)
            diags.append({'p':p,'W':W,'q':q,'model':model,**stats})
        offmask=~np.eye(actual.shape[-1],dtype=bool)
        abs_sw=np.abs(sw_tci-true)
        cutoff=float(np.quantile(abs_sw,.9))
        mask=abs_sw>=cutoff
        tail.append({'p':p,'W':W,'q':q,'SW0_abs_error_q90':cutoff,
                     'RR_abs_error_q90':float(np.quantile(np.abs(pred_rr-true),.9)),
                     'SW0_mae_on_top_decile_SW0_errors':float(abs_sw[mask].mean()),
                     'RR_mae_on_top_decile_SW0_errors':float(np.abs(pred_rr-true)[mask].mean()),
                     'top_decile_count':int(mask.sum()),
                     'analysis_note':'Descriptive ex-post selection on SW0 test errors; not an ex-ante prediction score'})
        rows.append({'p':p,'W':W,'q':q,
                     'SW0_tci_mae':_mae(sw_tci,true),
                     'ResidualRaw_tci_mae':_mae(pred_rr,true),
                     'Median_tci_mae':_mae(median_tci,true),
                     'RR_skill_pct':100*(1-_mae(pred_rr,true)/_mae(sw_tci,true)),
                     'Median_skill_pct':100*(1-_mae(median_tci,true)/_mae(sw_tci,true)),
                     'RR_vs_median_pct':100*(1-_mae(pred_rr,true)/_mae(median_tci,true))})

    if not paired:
        raise ValueError('No residual forecast artifacts were supplied')
    pair_df=pd.DataFrame(paired).sort_values(['p','W','q'])
    pair_df['BH_adjusted_p_72_TCI_family']=fdr_bh(pair_df.hac_p_two_sided.to_numpy())
    # Partial runs have a different multiplicity family and MUST NOT be labelled 72 tests.
    if len(pair_df)!=72:
        pair_df=pair_df.rename(columns={'BH_adjusted_p_72_TCI_family':'BH_adjusted_p_partial_TCI_family'})
    pair_df.to_csv(output_dir/'RR_vs_training_median_paired_inference.csv',index=False)
    pd.DataFrame(tail).to_csv(output_dir/'tail_error_diagnostics.csv',index=False)
    diag_df=pd.DataFrame(diags).sort_values(['p','W','q','model'])
    diag_df.to_csv(output_dir/'intensity_allocation_counterfactuals.csv',index=False)
    sum_df=pd.DataFrame(rows)
    sum_df.to_csv(output_dir/'configuration_TCI_static_dynamic.csv',index=False)
    byq=sum_df.groupby('q',as_index=False).agg(
        ResidualRaw_skill_pct=('RR_skill_pct','mean'),
        scalar_median_skill_pct=('Median_skill_pct','mean'),
        RR_vs_median_pct=('RR_vs_median_pct','mean'),
        RR_wins_vs_median=('RR_vs_median_pct',lambda z:int((z>0).sum())))
    if original_globals is not None:
        ref=Path(original_globals.get('REFERENCE_OUTPUTS_DIR','reference_outputs'))/'DY_constant_correction_by_horizon.csv'
        if ref.is_file() and len(sum_df)==72:
            existing=pd.read_csv(ref)
            byq=byq.merge(existing[['q','constant_matrix_skill_pct']],on='q',how='left')
    byq.to_csv(output_dir/'TCI_skill_by_horizon.csv',index=False)
    generate_figures(byq,diag_df,output_dir)

    if run_ablations:
        if original_globals is None:
            raise ValueError('Ablations require notebook functions and data in original_globals')
        adf=run_ablation_representative(artifacts,original_globals)
        adf.to_csv(output_dir/'feature_group_ablations_representative.csv',index=False)
        ablations=adf.to_dict('records')

    status={'configurations_evaluated':len(pair_df),
        'grid_complete_72':len(pair_df)==72,
        'mean_RR_skill_vs_median_pct':float(pair_df.RR_vs_median_skill_pct.mean()),
        'RR_wins_vs_median':int((pair_df.RR_vs_median_skill_pct>0).sum()),
        'RR_wins_vs_median_q_at_least_5':int((pair_df.loc[pair_df.q>=5,'RR_vs_median_skill_pct']>0).sum()),
        'HAC_p_below_0p05':int((pair_df.hac_p_two_sided<.05).sum()),
        'BH_p_below_0p05':int((pair_df.iloc[:,-1] <.05).sum()) if False else int((pair_df.filter(like='BH_adjusted_p').iloc[:,0]<.05).sum()),
        'bootstrap_168_positive_lower_bound':int((pair_df.bootstrap_168_low>0).sum()) if 168 in selected_blocks else None,
        'feature_ablations_executed':bool(ablations),
        'NOTE':'FDR applies to the evaluated TCI comparison family; full 72-only after publication run. Some overlapping configurations are highly dependent.'}
    (output_dir/'diagnostics_run_summary.json').write_text(json.dumps(status,indent=2))
    return status


def run_ablation_representative(artifacts,g):
    """Exploratory feature-group analysis using held-out origins."""
    out=[]
    Y=g['Y']; N=Y.shape[1]
    candidates=[(2,720,q) for q in (10,22,72)]
    for p,W,q in candidates:
        key=(p,W,q,'residual')
        if key not in artifacts: continue
        art=artifacts[key]
        if 'actual_val' not in art or 'sw0_val' not in art:
            raise ValueError('Ablations need actual_val/sw0_val in artifact; use revised notebook')
        tr,va,te=(np.asarray(art[x],int) for x in ('train_origins','val_origins','test_origins'))
        Sseq=g['get_Sseq'](Y,p,W,g['GFEVD_H'])
        raw=[g['raw_features'](Y,o) for o in (tr,va,te)]
        struct=[g['structure_features'](Sseq,o,W) for o in (tr,va,te)]
        # Existing structure feature ordering: N^2 levels, N^2 deltas, 3N+1 aggregates.
        ns=N*N
        feature_groups={
            'Raw280':[a for a in raw],
            'RawLags240':[a[:,:24*N] for a in raw],
            'RawPlusNetworkLevels':[np.c_[a,b[:,:ns]] for a,b in zip(raw,struct)],
            'RawPlusNetworkDeltas':[np.c_[a,b[:,ns:2*ns]] for a,b in zip(raw,struct)],
            'RawPlusNetworkAggregates':[np.c_[a,b[:,2*ns:]] for a,b in zip(raw,struct)],
            'RawPlusAllNetwork':[np.c_[a,b] for a,b in zip(raw,struct)],
        }
        rtr=(art['actual_train']-art['sw0_train']).reshape(len(tr),-1)
        rva=(art['actual_val']-art['sw0_val']).reshape(len(va),-1)
        for name,(xtr,xva,xte) in feature_groups.items():
            scaler,m,alpha,val_loss=g['fit_ridge_validation'](xtr,rtr,xva,rva,g['RIDGE_ALPHAS'])
            pred=g['project_simplex_rows'](art['sw0_test']+m.predict(scaler.transform(xte)).reshape(-1,N,N))
            mae=_mae(tci(pred),tci(art['actual_test']))
            out.append({'p':p,'W':W,'q':q,'feature_group':name,'n_features':int(xtr.shape[1]),
                        'alpha':float(alpha),'validation_residual_matrix_mae':float(val_loss),
                        'test_TCI_mae':mae,'test_TCI_skill_vs_SW0_pct':100*(1-mae/_mae(tci(art['sw0_test']),tci(art['actual_test']))),
                        'analysis_note':'Exploratory post-hoc study; do not tune models using test outcomes'})
    return pd.DataFrame(out)
