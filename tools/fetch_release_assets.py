"""Restore all large project files from the public GitHub release."""
from pathlib import Path
import json,urllib.request,hashlib,tempfile,zipfile,shutil
root=Path(__file__).resolve().parents[1]
m=json.loads((root/'release-assets.json').read_text('utf8'))
cache=root/'.asset-download';cache.mkdir(exist_ok=True)
for p in m['parts']:
 f=cache/p['name']
 if not f.exists() or f.stat().st_size!=p['bytes']:
  print('Downloading',p['name'],flush=True)
  urllib.request.urlretrieve('https://github.com/'+m['repository']+'/releases/download/'+m['tag']+'/'+p['name'],f)
 with f.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
 if digest!=p['sha256']:raise RuntimeError('Checksum mismatch: '+p['name'])
archive=cache/'large-files.zip'
with archive.open('wb') as out:
 for p in m['parts']:
  with (cache/p['name']).open('rb') as inp:shutil.copyfileobj(inp,out)
with zipfile.ZipFile(archive) as z:
 for info in z.infolist():
  target=(root/info.filename).resolve()
  if not target.is_relative_to(root):raise RuntimeError('Unsafe archive path')
 z.extractall(root)
for f in m['files']:
 if (root/f['path']).stat().st_size!=f['bytes']:raise RuntimeError('Restored size mismatch')
print('All large data, models and experiment checkpoints restored. Download cache: '+str(cache))
