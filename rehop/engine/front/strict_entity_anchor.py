"""Build and use a frozen entity alias index for supplemental edit evidence."""

import argparse
import hashlib
import io
import json
import re
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path


def alias_key(name):
    text = unicodedata.normalize('NFKC', name).strip().strip('"“”').strip().rstrip('.')
    return ' '.join(text.casefold().split())


class StrictEntityAnchor:
    def __init__(self, records, frozen_aliases):
        self.frozen_aliases = frozen_aliases
        self.records = list(records.values())
        self.by_subject = defaultdict(list)
        for i, triples in enumerate(self.records):
            for subject in {s for s, _, _ in triples}:
                self.by_subject[subject].append(i)

    def resolve(self, entity, original_question=None):
        key = alias_key(entity or '')
        subject = self.frozen_aliases.get(key)
        if subject is None or original_question is None:
            return subject
        pattern = r"(?<!\w)(?<!\w[./\-])" + re.escape(key) + r"(?!\w|[./\-]\w)"
        if not re.search(pattern, alias_key(original_question)):
            return None
        return subject

    def candidates(self, subject, allowed, retrieved):
        existing = set(retrieved)
        known = {edge for i in existing for edge in self.records[i]}
        return [i for i in self.by_subject.get(subject, ()) if i not in existing and
                any(s == subject and o in allowed.get((s, r), ()) and (s, r, o) not in known
                    for s, r, o in self.records[i])]


