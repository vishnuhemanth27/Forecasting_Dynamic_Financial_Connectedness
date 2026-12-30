"""Check dataset fingerprint and numerical links to manuscript findings.

Uses only archived results; it does not refit forecasting models or independently
validate upstream data provenance.
"""
from pathlib import Path
import hashlib, json, numpy as np, pandas as pd

root=Path(__file__).resolve().parents[1]
def read(rel): return pd.read_csv(root/rel)
def chk(cond,label):
    if not bool(cond): raise AssertionError(label)
    print('[OK]',label)

if __name__=='__main__':
    b=root/'data/returns_hourly_core.npz'
    if b.exists():
        h=hashlib.sha256(b.read_bytes()).hexdigest()
        m=json.loads((root/'config/core_protocol_manifest.json').read_text())
        chk(h==m['data_sha256'],'data SHA-256 equals protocol manifest')
        d=np.load(b,allow_pickle=False)
        chk(d['returns'].shape==(26303,10),'data dimensions 26303 x 10')
        chk(len(d['timestamps'])==26303 and len(d['assets'])==10,'timestamps and asset vector')
    else:
        print('[SKIP] data file not present (available on request): data checks skipped')
    s=read('results/forecasting/DY_submission_72_config_supplement.csv')
    chk(len(s)==72 and not s[['p','W','q']].duplicated().any(),'72 unique forecasting configurations')
    chk(abs(s.tci_skill_vs_SW0.mean()*100-3.917)<.01,'ResidualRaw vs SW0: mean 3.92% TCI skill')
    chk(int((s.tci_skill_vs_SW0>0).sum())==71,'ResidualRaw wins vs SW0: 71/72')
    chk(int((s.tci_hac_p_fdr_bh<.05).sum())==65,'Adjusted TCI significance vs SW0: 65/72')
    baseline = (1-s.sw0_tci_mae/s.persistence_tci_mae)*100
    chk(abs(baseline.mean()-25.21)<.05,'SW0 vs persistence: mean 25.2% TCI skill')
    c=read('results/calibration/DY_constant_correction_full_72.csv')
    chk(len(c)==72,'72 static-calibration configurations')
    chk(abs(c['const_matrix_tci_skill_pct'].mean()-.958)<.05,'mean residual-matrix calibration skill 0.96%')
    chk(abs(c['scalar_median_tci_skill_pct'].mean()-1.649)<.05,'median TCI calibration skill 1.65%')
    pi=read('results/inference/RR_vs_training_median_paired_inference.csv')
    chk(len(pi)==72 and not pi[['p','W','q']].duplicated().any(),'72 paired tests against median calibration')
    chk(int(((pi.q>=5)&(pi.mean_loss_advantage>0)).sum())==63,'multi-hour wins vs median: 63/63')
    chk(int(((pi.mean_loss_advantage>0)&(pi.hac_p_two_sided<.05)).sum())==34,'positive unadjusted HAC comparisons vs median: 34')
    chk(int(((pi.mean_loss_advantage>0)&(pi.BH_adjusted_p_72_TCI_family<.05)).sum())==2,'positive adjusted tests vs median: 2')
    chk(int((pi.bootstrap_168_low>0).sum())==39,'positive 168h block-bootstrap lower intervals: 39')
    diag=read('results/diagnostics/intensity_allocation_counterfactuals.csv')
    chk(len(diag)==288 and len(diag.model.unique())==4,'counterfactual panel: 72 x 4')
    matrix=diag.pivot(index=['p','W','q'],columns='model',values=['matrix_mae','tci_mae','diag_mae','offdiag_mae'])
    calc=lambda col,typ:float((100*(1-matrix[(col,typ)]/matrix[(col,'SW0')])).mean())
    chk(abs(calc('diag_mae','ResidualRaw')-2.592)<.03,'diagonal-entry MAE skill 2.59%')
    chk(abs(calc('offdiag_mae','ResidualRaw')+0.402)<.03,'off-diagonal MAE skill -0.40%')
    chk(abs(calc('matrix_mae','IntensityOnly')-0.5105)<.02,'intensity-only matrix MAE skill +0.51%')
    chk(abs(calc('matrix_mae','ResidualRaw')-0.295)<.02,'ResidualRaw matrix MAE skill +0.29%')
    chk(np.allclose(matrix[('tci_mae','IntensityOnly')],matrix[('tci_mae','ResidualRaw')],atol=1e-8),'intensity-only and residual TCI equal by construction')
    ab=read('results/diagnostics/feature_group_ablations_representative.csv')
    chk(len(ab)==18 and sorted(ab.q.unique())==[10,22,72],'feature ablation representative grid: 18 rows')
    ta=read('results/diagnostics/tail_error_diagnostics.csv')
    chk(len(ta)==72,'tail-error diagnostic: 72 configurations')
    chk(int((ta.RR_abs_error_q90<ta.SW0_abs_error_q90).sum())==69,'tail-error q90 improvements: 69/72')
    print('\nAll archived-result integrity checks passed.')
