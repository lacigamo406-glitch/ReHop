"""Author-side packer. Run from the repository root using python -m scripts.package_adapters."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from rehop.adapters import check_tensors
from rehop.assets import SEEDS, MODELS
from rehop.prepare import ROOT, MANIFESTS, manifest, digest
from rehop.score import check


def sha(b):
    return hashlib.sha256(b).hexdigest()


def package(source, output):
    pins = manifest('assets.sha256')
    model = MODELS['small']
    docs = ROOT.parent
    files = {name:(docs/name).read_bytes() for name in ('LICENSE','NOTICE','THIRD_PARTY.md')}
    files['README.md'] = (docs/'docs/selector.md').read_bytes()
    for seed in sorted(SEEDS):
        for filename in ('adapter_model.safetensors','adapter_config.json'):
            member = f'adapters/{seed}/{filename}'
            raw = (source/str(seed)/filename).read_bytes()
            check(sha(raw)==pins[member], f'Different original {member}')
            if filename.endswith('.json'):
                cfg = json.loads(raw)
                public = {**cfg, 'base_model_name_or_path':model['id']}
                raw = (json.dumps(public, indent=2, sort_keys=True)+'\n').encode()
                check({k for k in cfg if cfg[k] != public[k]}=={'base_model_name_or_path'},
                      'Unexpected metadata change')
                check(not any(isinstance(x,str) and Path(x).is_absolute() for x in public.values()),
                      'Private metadata')
            else:
                check_tensors(raw)
            files[member] = raw
    checks = {name:sha(data) for name,data in files.items()}
    listing = lambda items: ''.join(f'{checks[name]}  {name}\n' for name in sorted(items))
    files['SHA256SUMS'] = listing(checks).encode()
    with zipfile.ZipFile(output,'x') as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    (MANIFESTS/'adapters.sha256').write_text(listing(k for k in checks if k.startswith('adapters/')))
    record = dict(base=model['id'],base_revision=model['rev'],seeds=sorted(SEEDS),
                  zip_sha256=digest(output))
    (MANIFESTS/'selector.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    package(args.source, args.output)
