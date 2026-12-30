"""Execute the connectedness forecasting notebook in a project-root kernel."""
from pathlib import Path
import argparse,os,subprocess,sys

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--mode", choices=["quick","publication"],default="quick")
p.add_argument("--no-ablations",action="store_true")
a=p.parse_args()
nb=root/"core_forecasting.ipynb"
out=root/"workdir/executed_notebooks"
out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy()
env["DY_RUN_MODE"]=a.mode
env["DY_RUN_ABLATIONS"]="0" if a.no_ablations else "1"
env["MPLBACKEND"]="Agg"
env["PYTHONPATH"]=str(root)+os.pathsep+env.get("PYTHONPATH","")
cmd=[sys.executable,"-m","jupyter","nbconvert","--execute","--to","notebook",
     "--ExecutePreprocessor.timeout=-1", "--output", str(out/f"core_forecasting_{a.mode}.ipynb"),str(nb)]
print("Executing",a.mode,"mode; this may require substantial compute in publication mode",flush=True)
subprocess.run(cmd,cwd=root,env=env,check=True)
