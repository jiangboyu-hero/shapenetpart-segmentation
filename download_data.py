"""Download the user-specified archive with resume support and safe extraction."""
import argparse, hashlib, json, time, urllib.request, zipfile
from pathlib import Path

URL='https://huggingface.co/datasets/cminst/ShapeNet/resolve/main/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip'
SOURCE = Path(__file__).resolve().parent / 'experiments/data_source.json'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dest',default='data'); p.add_argument('--url',default=URL)
    p.add_argument('--sha256',help='Expected digest when using an alternative mirror')
    a=p.parse_args()
    dest=Path(a.dest); dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'shapenet_normal.zip'; partial=dest/'shapenet_normal.zip.partial'
    source = json.loads(SOURCE.read_text(encoding='utf-8')) if a.url == URL else {}
    expected = a.sha256 or source.get('sha256')
    complete_partial = partial.exists() and partial.stat().st_size == source.get('bytes')
    if not archive.exists() and not complete_partial:
        offset=partial.stat().st_size if partial.exists() else 0
        req=urllib.request.Request(a.url,headers={'Range':f'bytes={offset}-','User-Agent':'ShapeNetPart-coursework/1.0'})
        with urllib.request.urlopen(req,timeout=90) as response:
            resumed=response.status==206
            if resumed and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                raise IOError('Server returned an unexpected byte range')
            total=int(response.headers.get('Content-Length',0))+(offset if resumed else 0)
            downloaded=offset if resumed else 0; last=time.monotonic()
            with partial.open('ab' if resumed else 'wb') as f:
                while chunk:=response.read(4*1024*1024):
                    f.write(chunk); downloaded+=len(chunk)
                    if time.monotonic()-last>10:
                        print(f'Downloaded {downloaded/1e6:.1f}/{total/1e6:.1f} MB',flush=True); last=time.monotonic()
            if total and downloaded!=total: raise IOError('Incomplete download; rerun to resume')
    candidate = archive if archive.exists() else partial
    digest=hashlib.sha256()
    with candidate.open('rb') as f:
        while chunk:=f.read(8*1024*1024): digest.update(chunk)
    if expected and digest.hexdigest() != expected.lower():
        invalid = candidate.with_name(candidate.name + '.' + digest.hexdigest()[:12] + '.invalid')
        candidate.replace(invalid)
        raise ValueError(f'Archive checksum mismatch. Kept {invalid}; rerun to download again.')
    if candidate == partial:
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        base=dest.resolve()
        for member in z.infolist():
            if not (base/member.filename).resolve().is_relative_to(base): raise ValueError('Unsafe archive path')
        bad=z.testzip()
        if bad: raise ValueError(f'Corrupt archive member: {bad}')
        z.extractall(dest)
    (dest/'download_manifest.json').write_text(json.dumps({'url':a.url,'sha256':digest.hexdigest(),'bytes':archive.stat().st_size},indent=2))
    print('Dataset ready',flush=True)

if __name__=='__main__': main()
