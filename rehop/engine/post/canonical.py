"""Optional standard questions on unsupported ordinary hops of a frozen trace.

Inference uses one visible graph and one wording. Only the coordinator may
resolve a relation. The reader never sees the previous downstream answers.
"""
import core
import pair
from controller import key
from gate import phrase
from transition import (
    absent,
    bindings,
    pending_relation,
    same_entity,
    visible_evidence,
    outer_conflict,
)
from uniform import Resolver


def direct_query(p, name):
    if p not in core.bank or absent(name):
        return None
    template = core.bank[p][1]
    return template.replace("Alex", name) if template.count("Alex") == 1 else None


def initial_slot(tr, j, co):
    if j:
        return pending_relation(tr, j, co, core.bank)
    slot = core.decode({"trace": tr[:1]})[0]
    p, prob = co.predict(phrase(tr[0]))
    if prob >= 0.5 and slot == [p]:
        return dict(relation=p, confidence=prob, origin="initial")
    return None


def propose(view, v, state, terminal, base, old, co):
    tr = v["trace"]
    if (
        v["failure"]
        or not tr
        or state["protected"]
        or state["pick"] is not None
        or state["stop"] != "retain"
        or terminal["review"]["choice"] is not None
        or base["detail"]
        or old["proposal"]
        or old["committed"]
        or state.get("priority_review", {}).get("committed")
    ):
        return None
    if any(not core.consistent_input(tr, j) for j in range(len(tr))):
        return None
    # Only work from an explicit binding or an empty initial retrieval.
    # A confirmed binding has priority over revising an earlier free answer.
    options = [e for e in bindings(view, tr, True) if e["via"] in ("confirmed", "carried")]
    if len(tr) > 1 and not tr[0]["retrieved"]:
        options.append(
            dict(
                j=0,
                name=tr[0]["topic_entity"],
                sid=view.identify(tr[0]["topic_entity"]),
                via="root",
            )
        )
    for ev in options:
        j = ev["j"]
        t = tr[j]
        if t["phase1"]["action"] != "DEFER" or "subject_check" in t or "recovery" in t:
            continue
        # For a terminal re-read use only the existing no-evidence guard.
        if j == len(tr) - 1 and not state["guard"]:
            continue
        evidence = visible_evidence(view, t)
        if j:
            prior = view.bound_fact(tr[j - 1])
            if (
                [i for i, _ in evidence] != [ev["idx"]]
                or core.source(view, tr, j - 1) != prior.subject
                or view.lookup(prior.subject, prior.predicate) != [prior]
            ):
                continue
        choice = initial_slot(tr, j, co)
        if not choice:
            continue
        p = choice["relation"]
        query = direct_query(p, ev["name"])
        if (
            not query
            or key(query) == key(t["subquestion"])
            or (ev["sid"] and view.lookup(ev["sid"], p))
            or any(edge.predicate == p for _, edge in evidence)
            or outer_conflict(view, t, p, core.bank)
        ):
            continue
        return dict(
            **ev,
            p=p,
            origin=choice["origin"],
            confidence=round(float(choice["confidence"]), 8),
            kind="post_edit" if j else "empty_root",
            query=query,
        )
    return None


def supported(view, tr, j, p):
    """Do not displace a grounded edit with a speculative ordinary answer."""
    sid = core.source(view, tr, j)
    edges = view.lookup(sid, p) if sid else []
    return any(same_entity(view, e.value, tr[j]["answer"]) for e in edges)


def execute(view, question, v, proposal, old, co, reader, use_uniform=True):
    path = []

    def finish(reason):
        ok = reason == "complete"
        return dict(
            proposal=proposal,
            stop=reason,
            path=path,
            committed=ok,
            final=path[-1]["value"] if ok else old["final"],
            cost=dict(reader.cost) if reader is not None else dict(old["cost"]),
        )

    if not proposal:
        return finish("retain")
    tr = v["trace"]
    start = proposal["j"]
    name, sid = proposal["name"], proposal["sid"]
    root = tr[0]["topic_entity"]
    context = tr[:start]
    slots = core.decode({"trace": context})
    used = {slot[0] for slot in slots if len(slot) == 1}
    used.update(f.predicate for t in context if (f := view.bound_fact(t)))
    uniform = Resolver(co, core.bank)
    new_edge = False
    for j in range(start, len(tr)):
        desc = tr[j]["plan_subquestion"]
        step = dict(topic_entity=name, subquestion=desc, plan_subquestion=desc)
        context.append(step)
        if j == start:
            p, origin = proposal["p"], proposal["origin"]
        else:
            local = pending_relation(context, j, co, core.bank)
            if local:
                p, origin = local["relation"], local["origin"]
            else:
                pending = set(pair.mentions(desc, root)) - used
                if len(pending) < 2 or not use_uniform:
                    return finish("unresolved")
                p = uniform(
                    j, step, question, root, pending, pair.mentions(question, root), used
                )
                if not p:
                    return finish("unresolved")
                origin = "uniform"
        if p in used:
            return finish("repeated_slot")
        used.add(p)
        if j > start and not new_edge and supported(view, tr, j, p):
            return finish("prior_edit")
        edges = view.lookup(sid, p) if sid else []
        if len(edges) > 1:
            return finish("ambiguous_edit")
        ev = dict(j=j, name=name, sid=sid, p=p, origin=origin)
        if edges:
            (edge,) = edges
            idx = view.pool.text[edge.statement]
            assert (
                j > start
                and idx not in view.hidden
                and (sid, p) == (edge.subject, edge.predicate)
            )
            value, obj = edge.value, edge.obj
            ev.update(src="graph", idx=idx)
            new_edge = True
        else:
            if j == len(tr) - 1 and not start and not new_edge:
                return finish("no_new_edit")
            prompt = direct_query(p, name)
            if not prompt:
                return finish("unsupported_template")
            if j == start:
                assert proposal["query"] == prompt
            before = dict(reader.cost)
            value = reader(prompt, ())
            obj = view.identify(value) if value else None
            ev.update(
                src="plain", q=prompt, charge={k: reader.cost[k] - x for k, x in before.items()}
            )
        ev.update(value=value, obj=obj)
        path.append(ev)
        if absent(value):
            return finish("budget" if not ev.get("charge", {}).get("sequences") else "refused")
        if any((obj and obj == x["sid"]) or same_entity(view, x["name"], value) for x in path):
            return finish("cycle")
        if j < len(tr) - 1 and same_entity(view, tr[j]["answer"], value):
            return finish("rejoined")
        step["answer"] = value
        name, sid = value, obj
    if same_entity(view, old["final"], path[-1]["value"]):
        return finish("same_final")
    return finish("complete")
