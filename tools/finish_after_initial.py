"""Internal continuation for an already running first-stage process."""
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
while True:
    log = root/'experiments/logs/selection.log'
    if log.exists() and 'Test is blocked until' in log.read_text('utf8', errors='replace'):
        break
    if (root/'experiments/study_complete.json').exists():
        print('Study already complete', flush=True)
        raise SystemExit(0)
    time.sleep(5)
raise SystemExit(subprocess.call([sys.executable, '-u', '-X', 'utf8', '-m', 'training.complete_study', '--device', 'cuda'], cwd=root))
