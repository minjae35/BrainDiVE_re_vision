"""Restore the 13 pinned benchmark inputs. Reuse only SHA-256-identical bytes."""
from braindive_site import path as site_path
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path
from integrate import HERE,STUDY
from hub_ref import ensure_main_ref

MANIFEST=STUDY/'references/generation_audit/model_inputs.sha256'
PIN='83c6dec8c3a94959c75c3f1ff6b7b7c75f00523ec349bc908a66d81556b80c0f'
ROOT=HERE/'model-cache/hub'

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check(path,h):
    if sha(path)!=h:
        raise ValueError(f'Hash mismatch: {path}')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch-missing',action='store_true')
    parser.add_argument('--existing-cache',type=Path,action='append',default=[])
    parser.add_argument('--refs-only',action='store_true',
                        help='Repair local main refs for existing snapshots without rehashing or fetching weights')
    args=parser.parse_args()
    if args.refs_only and args.fetch_missing:
        parser.error('--refs-only cannot fetch missing files')
    os.umask(0o077)
    check(MANIFEST,PIN)
    files=[r.split() for r in MANIFEST.read_text().splitlines() if 'models--laion--CoCa' not in r]
    if len(files)!=13: raise ValueError('Unexpected manifest scope')
    ROOT.mkdir(parents=True,exist_ok=True)
    caches=[*args.existing_cache,site_path('model_cache'),Path.home()/'.cache/huggingface/hub']
    with (ROOT/'.bench-restore.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        revisions = sorted({(Path(rel).parts[0], Path(rel).parts[2]) for _, rel in files})
        if args.refs_only:
            for _, rel in files:
                if not (ROOT/rel).is_file():
                    raise FileNotFoundError(ROOT/rel)
            for repo, rev in revisions:
                ensure_main_ref(ROOT/repo, rev)
            print(f'{len(revisions)} offline main refs ready at {ROOT}')
            return
        records={}
        missing=[]
        for h,rel in files:
            dst=ROOT/rel
            if not dst.is_file():
                candidates=[c/rel for c in caches]
                for c in caches:
                    candidates.extend(c.glob('models--*/blobs/'+h))
                    if not rel.endswith('.safetensors'):
                        # HF CLIP tokenizer assets sometimes have identical bytes in other repos.
                        candidates.extend(c.glob('models--*/snapshots/*/'+dst.name))
                seen=set()
                for path in candidates:
                    if path.is_file() and path.resolve() not in seen:
                        seen.add(path.resolve())
                        if sha(path)==h:
                            dst.parent.mkdir(parents=True,exist_ok=True)
                            dst.symlink_to(path.resolve())
                            break
            if dst.is_file():
                check(dst,h)
                records[rel]=dict(expected=h,observed=h,bytes=dst.stat().st_size,path=str(dst.resolve()))
            else:
                records[rel]=dict(expected=h,observed=None)
                missing.append((h,rel))
        def receipt():
            out=ROOT.parent/'benchmark-models.json'
            tmp=out.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(manifest_sha256=PIN,files=records),indent=2))
            tmp.replace(out)
        receipt()
        for h,rel in missing:
            if not args.fetch_missing: continue
            repo,_,rev,*parts=Path(rel).parts
            dst=ROOT/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            tmp=dst.with_suffix(dst.suffix+'.partial')
            url='https://huggingface.co/'+repo.removeprefix('models--').replace('--','/')+'/resolve/'+rev+'/'+'/'.join(parts)
            if not tmp.is_file() or sha(tmp)!=h:
                subprocess.run(['curl','--fail','--location','--retry','3','--continue-at','-','--output',str(tmp),url],check=True)
            check(tmp,h)
            os.link(tmp,dst)
            tmp.unlink()
            records[rel]=dict(expected=h,observed=h,bytes=dst.stat().st_size,path=str(dst),source=url)
            receipt()
        count=sum(r['observed'] is not None for r in records.values())
        print(f'{count}/13 verified in {ROOT}',flush=True)
        if count!=13: raise SystemExit(2)
        for repo, rev in revisions:
            ensure_main_ref(ROOT/repo, rev)
if __name__=='__main__': main()
