"""Apply the same acceptance test to every suffix relation, using frozen train features."""
import re
import numpy as np
from gate import phrase, tokens


def ngrams(text):
    words = re.findall(r"(?u)\b\w\w+\b", text.lower())
    return set(words) | {x+" "+y for x,y in zip(words, words[1:])}


class Resolver:
    def __init__(self, coordinator, bank):
        self.co = coordinator
        self.bank = bank
        self.explicit = set()

    def grounded(self, local, question, root, label):
        # Only features occurring on both sides may vote. No bias / class prior.
        text = re.sub(r'(?<!\w)'+re.escape(root)+r'(?!\w)', ' ', question, flags=re.I) if root else question
        shared = ngrams(local) & ngrams(' '.join(tokens(text)))
        ids = sorted(self.co.lookup[w] for w in shared if w in self.co.lookup and 'slot' not in w.split())
        if not ids:
            return False
        logits = self.co.w[:,ids] @ self.co.ids[ids]
        leaders = np.flatnonzero(logits == logits.max())
        support = 1.0 / np.exp(logits-logits.max()).sum()
        return len(leaders)==1 and support >= 0.5 and self.co.labels[leaders[0]] == label

    def __call__(self, k, step, question, root, pending, original, used):
        # The same frozen classifier and threshold as the local conflict module.
        # Use the completed original trace, without reference subjects or answers.
        local = phrase(step)
        label, confidence = self.co.predict(local)
        if confidence < 0.5 or label not in self.bank or label in used:
            return None
        if pending and label not in pending:
            return None
        if label in original or self.grounded(local, question, root, label):
            if pending == {label}:
                self.explicit.add(k)
            return label
        return None

def disambiguate(tail, question, root, patterns, explicit):
    """A single explicit mention cannot authorize two requests.
    Leave repeated relations to the reader unless each has a separate mention.
    """
    from collections import Counter
    counts = Counter(p for _,p in tail if p)
    text = re.sub(r'(?<!\w)'+re.escape(root)+r'(?!\w)', ' ', question, flags=re.I) if root else question
    blocked = {p for p,n in counts.items() if n>1 and
               (p not in patterns or len(list(patterns[p].finditer(text))) < n)}
    # Prefer a single explicit occurrence over ambiguous descriptor matches.
    strong = Counter(p for k,p in tail if k in explicit)
    return [(k, p if p not in blocked or (strong[p]==1 and k in explicit) else None)
            for k,p in tail]
