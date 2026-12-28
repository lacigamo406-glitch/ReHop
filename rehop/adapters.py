"""Install the independently distributed, pinned selector deltas. CPU only."""
from pathlib import Path
import hashlib
import json
import tempfile
import zipfile
import numpy as np
from .assets import SEEDS, MODELS, check_adapter
from .prepare import MANIFESTS, manifest, digest
from .score import check


def check_tensors(raw):
    n = int.from_bytes(raw[:8], 'little')
    check(0 < n < 100000 and n + 8 < len(raw), 'Invalid tensor header')
    header = json.loads(raw[8:8+n])
    check(header.pop('__metadata__', {}) == {'format':'pt'}, 'Unexpected tensor metadata')
    shapes = {}
    for layer in range(28):
        for projection in ('k','q','v','o'):
            key = f'base_model.model.model.layers.{layer}.self_attn.{projection}_proj.lora_'
            shapes[key+'A.weight'] = [8,1536]
            shapes[key+'B.weight'] = [256 if projection in ('k','v') else 1536,8]
    check(set(header) == set(shapes), 'Unexpected modules')
    size = 0
    for name, row in sorted(header.items(), key=lambda item:item[1]['data_offsets'][0]):
        check(row['dtype']=='F32' and row['shape']==shapes[name], 'Unexpected LoRA tensor')
        start, end = row['data_offsets']
        check(start==size and end-start==4*int(np.prod(shapes[name])), 'Bad tensor offsets')
        size = end
    check(size == len(raw)-n-8, 'Length mismatch')
    values = np.frombuffer(raw, offset=8+n, dtype='<f4')
    check(np.isfinite(values).all(), 'Non-finite LoRA values')
    return len(header)


def install(work, archive):
    record = json.loads((MANIFESTS/'selector.json').read_text())
    check(digest(archive) == record['zip_sha256'], 'Unknown or altered selector ZIP')
    check(record['base_revision'] == MODELS['small']['rev'], 'Base checkpoint mismatch')
    target = work/'adapters'
    work.mkdir(exist_ok=True, parents=True)
    expected = manifest('adapters.sha256')
    check(set(expected) == {f'adapters/{seed}/{filename}' for seed in SEEDS
          for filename in ('adapter_config.json','adapter_model.safetensors')}, 'Bad selector manifest')
    with tempfile.TemporaryDirectory(dir=work) as tmp, zipfile.ZipFile(archive) as z:
        stage = Path(tmp)
        entries = z.namelist()
        check(len(entries)==len(set(entries)) and set(entries)==set(expected) |
              {'LICENSE','NOTICE','README.md','THIRD_PARTY.md','SHA256SUMS'}, 'Unexpected ZIP layout')
        for name, sha in expected.items():
            raw = z.read(name)
            check(hashlib.sha256(raw).hexdigest()==sha, f'Bad hash for {name}')
            if name.endswith('safetensors'):
                check(sha == manifest('assets.sha256')[name], 'Not an original seed')
                check_tensors(raw)
            else:
                check(json.loads(raw)['base_model_name_or_path']==MODELS['small']['id'], 'Wrong base ID')
            file = stage/name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(raw)
        for seed in SEEDS:
            check_adapter(stage/'adapters'/str(seed), seed, True)
        if target.exists():
            for name, sha in expected.items():
                check((work/name).is_file() and digest(work/name)==sha,
                      'Existing adapters differ. Choose a fresh work root.')
        else:
            (stage/'adapters').rename(target)
    return dict(verified_seeds=sorted(SEEDS), tensors_per_seed=224, original_tensor_bytes=True)
