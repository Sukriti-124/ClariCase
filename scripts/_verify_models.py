import subprocess, pathlib
from src.improved_model_1.predict import load_model
import src.improved_model_1.predict as P
from src.improved_model_1.config import ARTIFACT_DIR

# The exact file the Streamlit app loads:
model_path = ARTIFACT_DIR / 'model.joblib'
runtime_files = [
    model_path,
    pathlib.Path('src/explain/label_tables.json'),
    pathlib.Path('docs/metrics/improved_model_1/split_report.json'),
    pathlib.Path('docs/metrics/improved_model_1/run_info.json'),
    pathlib.Path('data/processed/team_mapping.csv'),
    pathlib.Path('data/processed/issue_canonical.csv'),
]

def tracked(f):
    r = subprocess.run(['git','ls-files','--error-unmatch',str(f)],
                       capture_output=True, text=True)
    return r.returncode == 0

def ignored(f):
    r = subprocess.run(['git','check-ignore',str(f)], capture_output=True, text=True)
    return r.returncode == 0  # 0 means it IS ignored

print('%-55s %8s %7s %8s %s' % ('file','exists','tracked','ignored','MB'))
for f in runtime_files:
    f = pathlib.Path(f)
    ex = f.exists()
    mb = ('%.1f' % (f.stat().st_size/1048576)) if ex and f.is_file() else '-'
    print('%-55s %8s %7s %8s %s' % (str(f), ex, tracked(f), ignored(f), mb))

# Prove the model actually loads:
print()
try:
    b = load_model(model_path)
    print('MODEL LOADS OK; keys:', sorted(list(b.keys()))[:6])
except Exception as e:
    print('MODEL LOAD FAILED:', type(e).__name__, str(e)[:160])
