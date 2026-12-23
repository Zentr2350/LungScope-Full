"""Download only the fixed public dataset version and verify its complete hash."""
import hashlib
import urllib.request
from pathlib import Path
from .prepare import ROOT

URL = 'https://www.kaggle.com/api/v1/datasets/download/anasmohammedtahir/covidqu?datasetVersionNumber=7'
EXPECTED = '2a91b372cdd104d05d472f79dc446dc9bb7e3ccc26f513cf971f64cabc151333'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def download():
    target = ROOT/'data/raw/covidqu-v7.zip'
    if target.exists():
        if sha(target) != EXPECTED:
            raise ValueError('Existing archive has an unexpected hash; keep it separately and investigate')
        print('The fixed archive is already present and verified')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix('.zip.part')
    if part.exists():
        raise FileExistsError('An unfinished .part file exists; preserve or remove it before restarting')
    request = urllib.request.Request(URL, headers={'User-Agent': 'LungScope-research/1.2'})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, part.open('xb') as f:
            total = 0
            while block := response.read(8*1024*1024):
                f.write(block); total += len(block)
                print(f'{total/1024/1024:.1f} MiB', flush=True)
        if sha(part) != EXPECTED:
            raise ValueError('Download does not match COVID-QU-Ex v7; no data was accepted')
        part.rename(target)
    except Exception:
        if part.exists():
            part.unlink()
        raise
    print(target)


if __name__ == '__main__':
    download()
