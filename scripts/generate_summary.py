"""Regenerate compact calibration summary and one figure from archived CSVs."""
from pathlib import Path
import sys
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from dy_diagnostics.analysis import generate_figures
ref=root/'results'/'forecasting'/'DY_submission_72_config_supplement.csv'
med=root/'results'/'calibration'/'DY_constant_correction_by_horizon.csv'
out=root/'workdir'/'generated_reports'
out.mkdir(parents=True,exist_ok=True)
s=pd.read_csv(ref);m=pd.read_csv(med)
if len(s)!=72 or len(m)!=8: raise ValueError('Unexpected configuration counts')
summary=s.groupby('q',as_index=False).agg(ResidualRaw_skill_pct=('tci_skill_vs_SW0',lambda x:100*x.mean()),matrix_skill_pct=('matrix_skill_vs_SW0',lambda x:100*x.mean()))
summary=summary.merge(m.drop(columns=['ResidualRaw_skill_pct']),on='q',how='left',validate='one_to_one')
summary.to_csv(out/'horizon_summary.csv',index=False)
# This generates the calibration curve; it does not regenerate every manuscript figure.
generate_figures(summary,None,out)
print('Saved descriptive reports to',out)
