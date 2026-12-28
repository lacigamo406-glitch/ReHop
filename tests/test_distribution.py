"""CPU-only distribution invariants."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from rehop import adapters, aliases, assets
from rehop.prepare import MANIFESTS, ROOT, manifest


class Distribution(unittest.TestCase):
    def test_revisions_and_seeds(self):
        data = json.loads((MANIFESTS/'selector.json').read_bytes())
        self.assertEqual(data['seeds'], sorted(assets.SEEDS))
        self.assertEqual(data['base_revision'], assets.MODELS['small']['rev'])
        self.assertEqual(data['base'], assets.MODELS['small']['id'])
        self.assertEqual(len(data['zip_sha256']), 64)
        original, public = manifest('assets.sha256'), manifest('adapters.sha256')
        self.assertEqual(len(public), 6)
        for seed in assets.SEEDS:
            path = f'adapters/{seed}/adapter_model.safetensors'
            self.assertEqual(original[path], public[path])
            cfg = f'adapters/{seed}/adapter_config.json'
            self.assertNotEqual(original[cfg], public[cfg])

    def test_unknown_zip_rejected_before_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            file = folder/'unknown.zip'
            file.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'Unknown or altered'):
                adapters.install(folder, file)
            self.assertFalse((folder/'adapters').exists())

    def test_missing_or_invalid_tensor_header(self):
        with self.assertRaises(ValueError):
            adapters.check_tensors(b'\x00'*16)
        with self.assertRaisesRegex(ValueError, 'Unexpected modules'):
            metadata = b'{"__metadata__":{"format":"pt"}}'
            adapters.check_tensors(len(metadata).to_bytes(8,'little')+metadata+b'\x00'*16)

    def test_aliases_are_external(self):
        self.assertFalse((ROOT/'engine/front/aliases.json').exists())
        self.assertFalse((ROOT/'engine/front/EAIR').exists())
        subjects = (ROOT/'resources/alias_subjects.txt').read_text().splitlines()
        self.assertEqual(len(subjects),5066)
        self.assertEqual(subjects, sorted(set(subjects)))

    def test_alias_collision_outside_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/'alias.tar.gz'
            raw = b'Q1\tAda\tFirst Author\tA\nQ2\tADA\n'
            with tarfile.open(archive,'w:gz') as tf:
                record = tarfile.TarInfo('dir/wikidata5m_entity.txt')
                record.size = len(raw)
                tf.addfile(record,io.BytesIO(raw))
            self.assertEqual(aliases.build_alias_table(archive, {'Q1'}),({'first author':'Q1'},1))
            with self.assertRaisesRegex(ValueError, 'Unexpected Wikidata5M'):
                aliases.build(archive,Path(tmp)/'aliases.json')
