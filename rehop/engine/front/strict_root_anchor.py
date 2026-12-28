"""Opt-in first-hop fallback for V4. Uses the same frozen unique alias map."""
import re
from collections import defaultdict
from strict_entity_anchor import StrictEntityAnchor, alias_key


class StrictRootAnchor(StrictEntityAnchor):
    def __init__(self, records, frozen_aliases, subject_names):
        super().__init__(records, frozen_aliases)
        ids = defaultdict(set)
        for name, subject in subject_names:
            ids[alias_key(name)].add(subject)
        self.canonical = {k for k, values in ids.items()
                          if len(values) == 1 and frozen_aliases.get(k) in values}
        self.max_words = max((len(name.split()) for name in self.canonical), default=0)

    def resolve(self, entity, original_question=None, *, first_subquestion=None):
        direct = super().resolve(entity, original_question)
        if direct is not None or not original_question or not first_subquestion:
            return direct
        # Do not override a recognized entity merely because it wasn't literal in the question.
        if super().resolve(entity) is not None:
            return None
        question = alias_key(original_question)
        sub = alias_key(first_subquestion)
        # Keep word boundaries identical to the original literal check, including hyphens.
        starts = [m.start() for m in re.finditer(r'(?<!\w)(?<!\w[./\-])\w', question)]
        ends = [m.end() for m in re.finditer(r'\w(?!\w|[./\-]\w)', question)]
        found = set()
        for start in starts:
            for end in ends:
                if end <= start:
                    continue
                name = question[start:end]
                if name.count(' ') >= self.max_words:
                    break
                if name not in self.canonical or name in alias_key(entity or ""):
                    continue
                subject = super().resolve(name, sub)
                if subject is not None and subject in self.by_subject:
                    found.add(subject)
                    if len(found) > 1:
                        return None
        return next(iter(found), None)
