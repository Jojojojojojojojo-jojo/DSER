from pathlib import Path
import csv, hashlib, sys, zipfile, json
root = Path(__file__).resolve().parent
def check(ok, label):
    if not ok:
        raise ValueError(label)
def digest(b):
    return hashlib.sha256(b).hexdigest()
for line in (root/'SHA256SUMS').read_text().splitlines():
    sha, name = line.split('  ', 1)
    check(digest((root/name).read_bytes()) == sha, name)
rows = list(csv.DictReader((root/'checkpoints.csv').read_text().splitlines()))
check(len(set(r['sha256'] for r in rows)) == len(rows) == 504, 'checkpoint count')
for name in sorted({r['archive'] for r in rows}):
    with zipfile.ZipFile(root/name) as z:
        batch = [r for r in rows if r['archive'] == name]
        check(len(z.namelist()) == len(batch), name)
        for r in batch:
            check(digest(z.read(r['file'])) == r['sha256'], r['file'])
        print(name, len(batch))
print('Archive checks passed')
if '--extract' in sys.argv:
    dst = root/'restored'
    dst.mkdir(exist_ok=False)
    for name in ['experiments.zip', 'heads_mvtec.zip', 'heads_btad.zip', 'heads_visa.zip']:
        with zipfile.ZipFile(root/name) as z:
            for key in z.namelist():
                check(dst in (dst/key).resolve().parents, key)
            z.extractall(dst)
    for f in dst.glob('*/LOCK.json'):
        for key, sha in json.loads(f.read_bytes()).items():
            if key != 'wrn.pth':
                check(digest((f.parent/key).read_bytes()) == sha, key)
    print('Restored and verified. Supply external wrn.pth before running.')
