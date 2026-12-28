"""Build the experiment's unique-entity index from a separately obtained dump."""
import io
import json
from pathlib import Path
import tarfile
import hashlib
from .engine.front.strict_entity_anchor import alias_key
from .score import check

ARCHIVE_SHA = '0330f580c9f7a57cbad949ac380835fdd2a2e14d96cc0f13fc435401d6b463a8'


def alias_rows(archive):
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            if not member.isfile() or Path(member.name).name != 'wikidata5m_entity.txt':
                continue
            with io.TextIOWrapper(tar.extractfile(member), encoding='utf-8') as content:
                for line in content:
                    subject, *aliases = line.rstrip('\n').split('\t')
                    yield subject, aliases
            return
    raise ValueError('Missing the Wikidata5M entity alias table')


def build_alias_table(archive, live_subjects):
    scoped = {}
    collisions = set()
    for subject, aliases in alias_rows(archive):
        if subject not in live_subjects:
            continue
        for key in map(alias_key, aliases):
            if len(key) >= 2 and scoped.setdefault(key, subject) != subject:
                collisions.add(key)
    for subject, aliases in alias_rows(archive):
        for key in map(alias_key, aliases):
            if key in scoped and subject != scoped[key]:
                collisions.add(key)
    return {key: subject for key, subject in sorted(scoped.items()) if key not in collisions}, len(collisions)


def build(archive, target):
    from .prepare import ROOT, digest, manifest
    check(digest(archive) == ARCHIVE_SHA, 'Unexpected Wikidata5M alias archive')
    subjects = set((ROOT/'resources/alias_subjects.txt').read_text().splitlines())
    check(len(subjects)==5066, 'Unexpected entity scope')
    aliases, collisions = build_alias_table(archive, subjects)
    table = dict(source='Wikidata5M entity alias snapshot', archive_sha256=ARCHIVE_SHA,
                 collision_keys_excluded=collisions, aliases=aliases)
    raw = (json.dumps(table, ensure_ascii=False, separators=(',', ':'))+'\n').encode()
    check(hashlib.sha256(raw).hexdigest()==manifest('sources.sha256')['front/aliases.json'],
          'Alias table does not match the frozen engine')
    target.write_bytes(raw)
