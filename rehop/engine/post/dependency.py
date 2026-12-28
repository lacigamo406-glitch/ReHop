"""One optional suffix trial per wording, downstream of the existing DTPJ route.

This module neither reads prediction files nor owns model weights. The caller
provides the same masked view, front trace, route, terminal review, relation
model, and an ordinary reader factory accepting the cumulative cost.
"""
from dataclasses import dataclass

import core
import pair
from binding_scope import commit_terminal
from canonical import direct_query, initial_slot, supported
from continuity import pending_relation, propose as disconnected
from controller import key
from handoff import same_entity
from reader import LIMITS
from state_recovery import absent, outer_conflict, visible_evidence
from transition import Mode, _after_binding, _after_replan, bindings
from uniform import Resolver


@dataclass(frozen=True)
class Plan:
    kind: str
    start: int
    name: str
    sid: str | None
    relations: tuple[str, ...]
    original: tuple
    edge: int | None = None

    @property
    def dynamic(self):
        return self.kind in ("empty_root", "post_edit")


def endpoint(view, tr, state, terminal):
    """Commit the existing terminal search or the staged subject review once."""
    if terminal["baseline"] != state["final"]:
        raise ValueError("Stale terminal review")
    review = terminal["review"]
    i = review["choice"]
    if i is not None:
        if state["guard"] or state["protected"] or state["pick"] is not None:
            raise ValueError("Terminal search conflicts with an existing owner")
        if not 0 <= i < len(view.pool.facts) or i in view.hidden:
            raise ValueError("Invalid terminal evidence")
        e = view.pool.facts[i]
        suffix = review["suffix"]
        if (
            view.lookup(e.subject, review["rel"]) != [e]
            or suffix["sid"] != e.subject
            or suffix["object_id"] != e.obj
            or suffix["relation"] != e.predicate
            or suffix["source"] != e.statement
            or suffix["replaces"] != tr[-1]["topic_entity"]
            or e.value != terminal["final"]
        ):
            raise ValueError("Terminal subject or object changed")
    elif terminal["final"] != state["final"]:
        raise ValueError("Missing terminal evidence")
    return commit_terminal(terminal, state.get("subject_check"))


def ordinary_start(view, tr, state, events, co):
    if state["stop"] != "retain" or state.get("priority_review", {}).get("committed"):
        return
    if not all(core.consistent_input(tr, j) for j in range(len(tr))):
        return
    options = [
        (e["j"], e["sid"], e["idx"]) for e in events if e["via"] in {"confirmed", "carried"}
    ]
    if len(tr) > 1 and not tr[0]["retrieved"]:
        options.append((0, view.identify(tr[0]["topic_entity"]), None))
    for j, sid, idx in options:
        t = tr[j]
        if t["phase1"]["action"] != "DEFER" or "subject_check" in t or "recovery" in t:
            continue
        if j == len(tr) - 1 and not state["guard"]:
            continue
        evidence = visible_evidence(view, t)
        if j:
            previous = view.bound_fact(tr[j - 1])
            if (
                [i for i, _ in evidence] != [idx]
                or core.source(view, tr, j - 1) != previous.subject
                or view.lookup(previous.subject, previous.predicate) != [previous]
            ):
                continue
        slot = initial_slot(tr, j, co)
        if not slot:
            continue
        p = slot["relation"]
        prompt = direct_query(p, t["topic_entity"])
        if (
            not prompt
            or key(prompt) == key(t["subquestion"])
            or (sid and view.lookup(sid, p))
            or any(e.predicate == p for _, e in evidence)
            or outer_conflict(view, t, p, core.bank)
        ):
            continue
        return Plan(
            "post_edit" if j else "empty_root",
            j,
            t["topic_entity"],
            sid,
            (p,),
            tuple(h["answer"] for h in tr[j:]),
        )


def select(view, question, v, state, terminal, co):
    """Choose before making any model request. A failed trial cannot retry another route."""
    tr = v["trace"]
    if v["failure"] or not tr or state["protected"] or terminal["review"]["choice"] is not None:
        return
    request = disconnected(view, v, state, terminal, co, core.bank)
    if request:
        j = request["j"]
        rest = core.decode(v)[j + 1 :]
        if any(len(slot) != 1 for slot in rest):
            raise ValueError("Unresolved fixed plan")
        return Plan(
            "disconnected",
            j,
            request["name"],
            request["sid"],
            (request["relation"], *(slot[0] for slot in rest)),
            tuple(h["answer"] for h in tr[j:]),
        )
    mode = Mode(relation=True, inherit=True, preserve_syntax=True, read_isolated=True)
    events = bindings(view, tr, True)
    request = None
    if not state["guard"]:
        if state["pick"] is not None:
            request = _after_replan(view, question, tr, state, co, core.bank, mode)
        elif state["stop"] == "retain":
            request = _after_binding(view, tr, events, co, core.bank, mode)
    if request:
        j = request["j"]
        prior = (
            tuple(h["value"] for h in state["path"][request["offset"] :])
            if request["cause"] == "replan"
            else tuple(h["answer"] for h in tr[j:])
        )
        return Plan(
            request["cause"],
            j,
            request["name"],
            request["sid"],
            tuple(request["order"]),
            prior,
            request.get("edge"),
        )
    if state["pick"] is None:
        return ordinary_start(view, tr, state, events, co)


def next_relation(context, question, root, used, co, uniform):
    j = len(context) - 1
    local = pending_relation(context, j, co, core.bank)
    if local:
        return local["relation"], local["origin"]
    step = context[-1]
    pending = set(pair.mentions(step["plan_subquestion"], root)) - used
    if len(pending) < 2 or uniform is None:
        return None, "unresolved"
    return (
        uniform(j, step, question, root, pending, pair.mentions(question, root), used),
        "uniform",
    )


def resolve(view, question, v, state, terminal, co, make_reader, *, use_uniform=True):
    """Run one private trial. Only complete paths can replace the fallback."""
    tr = v["trace"]
    if state["front"] != v["answer"]:
        raise ValueError("Stale front trace")
    if terminal is None:
        terminal = dict(baseline=state["final"], final=state["final"], review=dict(choice=None))
    fallback = endpoint(view, tr, state, terminal)
    plan = select(view, question, v, state, terminal, co)
    reader = None
    path = []
    cost = dict(state["cost"])

    def close(stop):
        ok = stop == "complete"
        if ok and len(path) != len(tr) - plan.start:
            raise ValueError("Incomplete suffix")
        total = dict(reader.cost) if reader is not None else cost
        if any(not 0 <= cost[f] <= total[f] <= n for f, n in LIMITS.items()):
            raise ValueError("Invalid cumulative budget")
        return dict(
            final=path[-1]["value"] if ok else fallback,
            prior=fallback,
            committed=ok,
            stop=stop,
            cost=total,
            path=path,
            kind=plan.kind if plan else None,
            start=plan.start if plan else None,
        )

    if not plan:
        return close("retain")
    start = plan.start
    slots = plan.relations
    if len(plan.original) != len(tr) - start or (
        not plan.dynamic and len(slots) != len(plan.original)
    ):
        return close("misaligned")
    if not plan.dynamic and any(a == b for a, b in zip(slots, slots[1:])):
        return close("repeat_in_plan")
    name, sid = plan.name, plan.sid
    ctx = list(tr[:start])
    used = {s[0] for s in core.decode({"trace": ctx}) if len(s) == 1}
    used.update(e.predicate for t in ctx if (e := view.bound_fact(t)))
    seen = set()
    if plan.kind == "replan":
        prefix = state["path"][: -len(slots)]
        if not prefix or prefix[-1]["value"] != name:
            raise ValueError("Stale replan")
        seen.update((x.get("sid") or key(x["name"]), x.get("p")) for x in prefix)
    root = tr[0]["topic_entity"]
    uniform = Resolver(co, core.bank) if use_uniform else None
    new_edit = False
    for j in range(start, len(tr)):
        desc = tr[j]["plan_subquestion"]
        ctx.append(dict(topic_entity=name, subquestion=desc, plan_subquestion=desc))
        if plan.dynamic and j > start:
            p, origin = next_relation(ctx, question, root, used, co, uniform)
        else:
            p, origin = slots[j - start], "planned"
        if not p:
            return close("unresolved")
        if plan.dynamic and p in used:
            return close("repeated_slot")
        used.add(p)
        if plan.dynamic and j > start and not new_edit and supported(view, tr, j, p):
            return close("prior_edit")
        marker = (sid or key(name), p)
        if marker in seen:
            return close("cycle")
        seen.add(marker)
        hop = dict(j=j, name=name, sid=sid, p=p, origin=origin)
        edges = view.lookup(sid, p) if sid else []
        if len(edges) > 1:
            return close("ambiguous_edit")
        idx = view.pool.text[edges[0].statement] if edges else None
        if j == start and idx != plan.edge:
            raise ValueError("The starting evidence changed")
        if edges:
            (edge,) = edges
            if idx in view.hidden or (edge.subject, edge.predicate) != (sid, p):
                raise ValueError("Invisible or mismatched evidence")
            value, obj = edge.value, edge.obj
            if absent(value):
                return close("invalid_edge")
            hop.update(src="graph", idx=idx)
            new_edit = True
        else:
            if plan.kind == "empty_root" and j == len(tr) - 1 and not new_edit:
                return close("no_new_edit")
            prompt = direct_query(p, name)
            if not prompt:
                return close("unsupported_template")
            if reader is None:
                reader = make_reader(dict(cost))
            calls = reader.calls
            value = reader(prompt, ())
            obj = view.identify(value) if value else None
            hop.update(src="plain", q=prompt)
        hop.update(value=value, obj=obj)
        path.append(hop)
        if absent(value):
            return close("budget" if not edges and calls == reader.calls else "refusal")
        if key(name) == key(value) or (obj and sid == obj):
            return close("cycle")
        if plan.dynamic and any(
            (obj and obj == x["sid"]) or same_entity(view, x["name"], value) for x in path
        ):
            return close("cycle")
        old = plan.original[j - start]
        if plan.kind == "disconnected":
            # This family compares the rejoined terminal subject after reading the chain.
            if j == start and key(value) == key(old):
                return close("same_local")
        elif same_entity(view, old, value) and (not plan.dynamic or j < len(tr) - 1):
            return close("same_step" if not plan.dynamic and j == start else "rejoined")
        ctx[-1]["answer"] = value
        name, sid = value, obj
    if plan.kind == "disconnected" and len(path) > 1:
        if key(path[-1]["name"]) == key(tr[-1]["topic_entity"]):
            return close("same_terminal_input")
        if any(
            same_entity(view, hop["value"], old) for hop, old in zip(path[:-1], plan.original)
        ):
            return close("rejoined")
    if plan.dynamic and same_entity(view, fallback, path[-1]["value"]):
        return close("same_final")
    return close("complete")
