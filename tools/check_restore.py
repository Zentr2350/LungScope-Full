"""Restore the executable distribution and test it from a new directory."""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    active = json.loads((ROOT/'models/active.json').read_text('utf8'))
    files = [ROOT/'main.py', ROOT/'requirements.txt', ROOT/'start.bat', ROOT/'setup.bat', ROOT/'models/active.json']
    files += [p for p in (ROOT/'lungscope').rglob('*.py')]
    files += [ROOT/'models'/m['file'] for m in active['models'].values()]
    files += [p for p in (ROOT/'data/samples').glob('*.png')]
    archive = ROOT/'reports/backup_runtime.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files:
            z.write(p, 'runtime/'+p.relative_to(ROOT).as_posix())
    with tempfile.TemporaryDirectory(prefix='LungScope_restore_') as temp:
        before = time.perf_counter()
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(temp)
        restored = Path(temp)/'runtime'
        for entry in active['models'].values():
            assert sha(restored/'models'/entry['file']) == entry['sha256']
        elapsed = time.perf_counter()-before
        out = ROOT/'reports/restored_gui'
        with (ROOT/'reports/restore_native.log').open('w', encoding='utf8') as log:
            subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'tools/nativecheck.py'), str(restored),
                            str(ROOT/'data/raw'), str(out), 'cpu'], stdout=log, stderr=subprocess.STDOUT, check=True)
        gui = json.loads((out/'cpu_gui.json').read_text('utf8'))
        result = dict(status='passed', archive_sha256=sha(archive), files=len(files),
                      extract_and_verify_s=elapsed, restored_gui_start_s=gui['start_s'],
                      restored_analysis_response_s=gui['response_s'], class_code=gui['result']['class_code'],
                      models=active['models'], installed_environment=True)
        (ROOT/'reports/restore.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), 'utf8')
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
