from dataclasses import dataclass
from collections import defaultdict
from itertools import permutations
import unicodedata
import re


def key(x):
    text = unicodedata.normalize("NFKC", x or "").casefold()
    return " ".join(text.strip(' ."“”').split())


@dataclass(frozen=True)
class Edge:
    subject: str
    predicate: str
    obj: str
    name: str
    prompt: str
    value: str

    @property
    def statement(self):
        return self.prompt.format(self.name) + " " + self.value


class Memory:
    """An immutable global index, viewed through per-example row masks."""

    def __init__(self, facts, aliases):
        self.facts = tuple(Edge(*f) for f in facts)
        self.by_name, self.by_key = defaultdict(list), defaultdict(list)
        self.text = {}
        self.aliases = aliases
        for i, e in enumerate(self.facts):
            self.by_name[key(e.name)].append(i)
            self.by_key[e.subject, e.predicate].append(i)
            if e.statement in self.text:
                raise ValueError("Non-unique evidence text")
            self.text[e.statement] = i

    def view(self, hidden):
        return View(self, frozenset(hidden))


@dataclass(frozen=True)
class View:
    pool: Memory
    hidden: frozenset

    def identify(self, name):
        k = key(name)
        if not k:
            return None
        ids = {
            self.pool.facts[j].subject for j in self.pool.by_name.get(k, ()) if j not in self.hidden
        }
        alias = self.pool.aliases.get(k)
        if alias:
            ids.add(alias)
        return next(iter(ids)) if len(ids) == 1 else None

    def lookup(self, s, p):
        return [
            self.pool.facts[j] for j in self.pool.by_key.get((s, p), ()) if j not in self.hidden
        ]

    def bound_fact(self, step):
        a = step["phase1"]
        if a["action"] == "DEFER":
            return None
        j = a["fact_id"] - 1
        if not 0 <= j < len(step["retrieved"]):
            raise ValueError("Out of range fact id")
        i = self.pool.text[step["retrieved"][j]]
        if i in self.hidden:
            raise ValueError("Hidden evidence in trace")
        e = self.pool.facts[i]
        if e.value != step["answer"]:
            raise ValueError("Inconsistent V4 binding")
        return e



