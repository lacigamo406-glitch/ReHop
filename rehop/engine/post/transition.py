"""Optional state transitions on an existing V4 + DTPJ inference trace.

The public entry point takes one wording's runtime objects, never a case ID.
Graph lookups, including identity resolution, use its masked view exclusively.
"""
from dataclasses import dataclass

import core
from controller import key
from gate import phrase
from state_recovery import absent, outer_conflict, visible_evidence
from continuity import pending_relation
from handoff import same_entity


@dataclass(frozen=True)
class Mode:
    relation: bool = False
    inherit: bool = False
    preserve_syntax: bool = False
    read_isolated: bool = False


MODES = {
    "baseline": Mode(),
    "identity": Mode(inherit=True),
    "local": Mode(relation=True),
    "relation": Mode(relation=True, preserve_syntax=True),
    "combined": Mode(relation=True, inherit=True, preserve_syntax=True),
    "identity_read": Mode(inherit=True, read_isolated=True),
    "combined_read": Mode(True, True, True, True),
}


def link(view, name, previous, inherit):
    """Carry exactly one continuous binding. Text never invents an object ID."""
    linked = view.identify(name)
    if not inherit or not previous or absent(name) or key(previous.value) != key(name):
        return linked, "name"
    idx = view.pool.text[previous.statement]
    if idx in view.hidden or view.pool.facts[idx] != previous:
        raise ValueError("Invalid ID provenance")
    if view.lookup(previous.subject, previous.predicate) != [previous]:
        return linked, "ambiguous_edge"
    if linked and linked != previous.obj:
        return None, "conflict"
    if not linked:
        possibilities = {
            view.pool.facts[i].subject
            for i in view.pool.by_name.get(key(name), ())
            if i not in view.hidden
        }
        alias = view.pool.aliases.get(key(name))
        if alias:
            possibilities.add(alias)
        if possibilities - {previous.obj}:
            return None, "ambiguous_name"
    return previous.obj, "confirmed" if linked else "carried"


def bindings(view, trace, inherit):
    """Use the selected triple, never an arbitrary candidate matching answer text."""
    events = []
    for j in range(1, len(trace)):
        edge = view.bound_fact(trace[j - 1])
        if not edge or not core.consistent_input(trace, j):
            continue
        name = trace[j]["topic_entity"]
        sid, origin = link(view, name, edge, inherit)
        events.append(
            dict(j=j, name=name, sid=sid, via=origin, idx=view.pool.text[edge.statement])
        )
    return events


def _tail(trace, start):
    rest = core.decode({"trace": trace})[start + 1 :]
    if any(len(s) != 1 for s in rest):
        return None
    return [s[0] for s in rest]


def _surface(step, pred, resolver, bank, following):
    """Remove only the resolved role, preserving prepositions and word order.
    Require observed transitions on both sides of this implicit predicate.
    """
    if not following or pred not in core.patterns:
        return None
    local = phrase(step)
    pattern = core.patterns[pred]
    if len(list(pattern.finditer(local))) != 1:
        return None
    residual = " ".join(pattern.sub(" ", local).split())
    label, confidence = resolver.predict(residual)
    if (
        not residual
        or label not in bank
        or label == pred
        or confidence < 0.5
        or not resolver.counts[pred, label]
        or not resolver.counts[label, following[0]]
    ):
        return None
    return dict(relation=label, confidence=confidence, origin="role_removed")


def _plan(view, ts, j, option, name, sid, bank, cause, **extra):
    rest = _tail(ts, j)
    p = option["relation"]
    if rest is None or not sid or absent(name):
        return None
    order = [p, *rest]
    if any(x == y for x, y in zip(order, order[1:])):
        return None
    if any(
        r not in bank
        or bank[r][1].count("Alex") != 1
        or outer_conflict(view, ts[j + offset], r, bank)
        for offset, r in enumerate(order)
    ):
        return None
    return dict(cause=cause, j=j, name=name, sid=sid, order=order, **option, **extra)


def _after_replan(view, question, ts, state, resolver, bank, mode):
    """Reopen a missing or already-used slot on a *committed* new prefix."""
    pick, path = state["pick"], state["path"]
    if (
        not mode.relation
        or not pick
        or state["stop"] != "complete"
        or len(path) < 2
        or state["final"] != path[-1].get("value")
    ):
        return None
    if pick["kind"] == "pair" and path[1].get("src") != "edit":
        return None
    for u, hop in enumerate(path[1:], 1):
        if pick["kind"] == "pair":
            if hop.get("stage") != "tail" or "tail" in pick:
                continue
            j = pick["j"] + u - 1
            if j >= len(ts) or len(ts) != pick["j"] + len(path) - 1:
                continue  # no positional guesses after a skipped or merged tail
        else:
            j = hop["j"]
            if j <= path[u - 1]["j"] or hop.get("h", 0) != 0:
                continue
        prev, name = path[u - 1], hop["name"]
        if prev.get("value") != name or absent(name):
            continue
        consumed = {e["p"] for e in path[:u] if e.get("p")}
        old = hop.get("p")
        if old and old not in consumed:
            continue
        if old in core.patterns and len(list(core.patterns[old].finditer(question))) > 1:
            continue  # genuine repetition can be intentional
        bound = None
        if prev["src"] in ("graph", "edit"):
            idx = prev.get("idx", prev.get("edge"))
            if idx in view.hidden:
                raise ValueError("Hidden predecessor")
            bound = view.pool.facts[idx]
            if (bound.subject, bound.predicate, bound.obj, bound.value) != (
                prev["sid"],
                prev["p"],
                prev["obj"],
                name,
            ):
                raise ValueError("Broken graph handoff")
        sid, via = link(view, name, bound, mode.inherit)
        if not sid or (hop.get("sid") and sid != hop["sid"]):
            continue
        option = pending_relation(ts, j, resolver, bank)
        if not option and mode.preserve_syntax and old and old == prev.get("p"):
            option = _surface(ts[j], old, resolver, bank, _tail(ts, j))
        if not option or option["relation"] in consumed:
            continue
        edges = view.lookup(sid, option["relation"])
        if len(edges) != 1 or same_entity(view, edges[0].value, hop.get("value")):
            continue
        return _plan(
            view,
            ts,
            j,
            option,
            name,
            sid,
            bank,
            "replan",
            via=via,
            old=old,
            offset=u,
            edge=view.pool.text[edges[0].statement],
        )
    return None


def _after_binding(view, ts, events, resolver, bank, mode):
    """Isolate ID propagation from the additional direct-question intervention."""
    for ev in events:
        if ev["via"] != "carried":
            continue
        j, sid = ev["j"], ev["sid"]
        step, idx = ts[j], ev["idx"]
        previous = view.pool.facts[idx]
        option = pending_relation(ts, j, resolver, bank)
        if not option or option["relation"] == previous.predicate:
            continue
        matches = view.lookup(sid, option["relation"])
        if matches:
            if len(matches) != 1 or same_entity(view, matches[0].value, step["answer"]):
                continue
            return _plan(
                view,
                ts,
                j,
                option,
                ev["name"],
                sid,
                bank,
                "id_lookup",
                prior=idx,
                edge=view.pool.text[matches[0].statement],
            )
        if (
            not mode.read_isolated
            or j == len(ts) - 1
            or step["phase1"]["action"] != "DEFER"
            or "subject_check" in step
            or "recovery" in step
        ):
            continue
        if [i for i, _ in visible_evidence(view, step)] != [idx]:
            continue
        if any(
            i != idx and i not in view.hidden and sid in (e.subject, e.obj)
            for i, e in enumerate(view.pool.facts)
        ):
            continue
        return _plan(view, ts, j, option, ev["name"], sid, bank, "direct", prior=idx)
    return None


def plan(view, question, v, state, terminal, previous, resolver, bank, mode):
    ts = v["trace"]
    events = bindings(view, ts, mode.inherit)
    if (
        v["failure"]
        or state["guard"]
        or state["protected"]
        or terminal["review"]["choice"] is not None
        or previous["detail"]
    ):
        return events, None
    if state["pick"] is not None:
        return events, _after_replan(view, question, ts, state, resolver, bank, mode)
    if mode.inherit and state["stop"] == "retain":
        return events, _after_binding(view, ts, events, resolver, bank, mode)
    return events, None


def run_suffix(view, v, state, previous, decision, bank, reader):
    """Speculate in a private buffer. A failed suffix never replaces the base."""
    prior = previous["final"]
    path = []

    def finish(reason):
        ok = reason == "complete"
        return dict(
            final=path[-1]["value"] if ok else prior,
            path=path,
            stop=reason,
            committed=ok,
            cost=dict(reader.cost),
        )

    pos = decision["j"]
    ts = v["trace"]
    name, sid = decision["name"], decision["sid"]
    if len(decision["order"]) != len(ts) - pos:
        raise ValueError("Partial suffix")
    if decision["cause"] == "replan":
        off = decision["offset"]
        prior_steps = state["path"][off:]
        if state["path"][off - 1]["value"] != name or prior_steps[0]["name"] != name:
            raise ValueError("Stale recomputed prefix")
        before = [s["value"] for s in prior_steps]
        seen = {(s.get("sid") or key(s["name"]), s.get("p")) for s in state["path"][:off]}
    else:
        edge = view.bound_fact(ts[pos - 1])
        if (
            not edge
            or (name, sid) != (edge.value, edge.obj)
            or view.pool.text[edge.statement] != decision["prior"]
        ):
            raise ValueError("Stale ID")
        before = [s["answer"] for s in ts[pos:]]
        seen = set()
    if len(before) != len(decision["order"]):
        return finish("misaligned")
    for k, p in enumerate(decision["order"]):
        if absent(name):
            return finish("empty_subject")
        marker = (sid or key(name), p)
        if marker in seen:
            return finish("cycle")
        seen.add(marker)
        event = dict(j=pos + k, name=name, sid=sid, p=p)
        edges = view.lookup(sid, p) if sid else []
        if len(edges) > 1:
            return finish("ambiguous")
        if k == 0:
            idx = view.pool.text[edges[0].statement] if edges else None
            if idx != decision.get("edge") or (idx is None) != (decision["cause"] == "direct"):
                raise ValueError("Stale proposal")
        if edges:
            edge = edges[0]
            idx = view.pool.text[edge.statement]
            if idx in view.hidden or (edge.subject, edge.predicate) != (sid, p):
                raise ValueError("Invalid graph access")
            value, obj = edge.value, edge.obj
            event.update(src="graph", idx=idx, value=value, obj=obj)
        else:
            prompt = bank[p][1].replace("Alex", name)
            calls = reader.calls
            value = reader(prompt, ())
            event.update(src="plain", q=prompt, value=value)
            if absent(value):
                path.append(event)
                return finish("budget" if calls == reader.calls else "refusal")
            obj = view.identify(value)
        path.append(event)
        if absent(value) or key(value) == key(name) or (sid and sid == obj):
            return finish("invalid")
        if same_entity(view, value, before[k]):
            return finish("same_step" if k == 0 else "rejoined")
        name, sid = value, obj
    return finish("complete")


def apply_one(
    view, question, v, state, terminal, previous, resolver, bank, factory, modes=None
):
    """Return separate decisions per arm, sharing only identical work on this wording."""
    results = {}
    evaluated = {}
    for label, mode in (MODES if modes is None else modes).items():
        events, proposal = plan(
            view, question, v, state, terminal, previous, resolver, bank, mode
        )
        if not proposal:
            result = dict(
                final=previous["final"],
                cost=previous["cost"],
                path=[],
                committed=False,
                stop="retain",
            )
        else:
            signature = (
                proposal["cause"],
                proposal["j"],
                proposal["sid"],
                proposal["name"],
                tuple(proposal["order"]),
                proposal.get("edge"),
                proposal.get("offset"),
            )
            if signature not in evaluated:
                reader = factory(previous["cost"], label)
                evaluated[signature] = run_suffix(
                    view, v, state, previous, proposal, bank, reader
                )
            result = evaluated[signature]
        results[label] = dict(proposal=proposal, **result)
        if mode.inherit:
            results[label]["bindings"] = events
    return results
