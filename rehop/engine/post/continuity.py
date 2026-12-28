"""An optional disconnected-entity branch of the existing DTPJ executor."""
import re

import core
from controller import key
from gate import phrase
from state_recovery import absent, visible_evidence, outer_conflict


def pending_relation(trace, index, resolver, bank):
    """A discourse role like 'that founder' is not necessarily the next goal."""
    slots = core.decode({"trace": trace[:index + 1]})
    used = {r for slot in slots[:-1] if len(slot) == 1 for r in slot}
    last = trace[index - 1].get("recovery", {})
    if last.get("outcome") == "revised":
        used.add(last["relation"])
    explicit = set(slots[-1]) - used
    if len(explicit) > 1:
        return None
    local = phrase(trace[index])
    label, confidence = resolver.predict(local)
    origin = "local"
    if label in used:
        # For a repeated role, require a distinct remaining content cue.
        for relation in sorted(used):
            if relation in core.patterns:
                local = core.patterns[relation].sub(" ", local)
        residual = re.sub(
            r"\b(?:identify|determine|find|who|what|which|where|when|that|this|is|are|the|of|a|an|slot)\b",
            " ", local,
        ).strip()
        if not residual:
            return None
        label, confidence = resolver.predict(residual)
        origin = "residual"
    if label not in bank or label in used or confidence < .5 or (explicit and label not in explicit):
        return None
    previous = last.get("relation") if last.get("outcome") == "revised" else (
        slots[-2][0] if len(slots[-2]) == 1 else None
    )
    if previous and not resolver.counts[previous, label]:
        return None
    return dict(relation=label, confidence=confidence, origin=origin)


def propose(view, v, state, terminal, resolver, bank):
    """Look only at actual visible evidence. No edit count or reference chain."""
    if (v["failure"] or state["protected"] or state["pick"] is not None
            or state["stop"] != "retain" or terminal["review"]["choice"] is not None):
        return None
    trace = v["trace"]
    slots = core.decode(v)
    for j, step in enumerate(trace[1:], 1):
        if state["guard"] and j == len(trace) - 1:
            continue
        topic = step["topic_entity"]
        if not step["retrieved"] or absent(topic) or not core.consistent_input(trace, j):
            continue
        sid = view.identify(topic)
        if not sid or sid != core.source(view, trace, j):
            continue
        evidence = visible_evidence(view, step)
        if any(sid in (e.subject, e.obj) or key(topic) in (key(e.name), key(e.value))
               for _, e in evidence):
            continue
        # Preserve inverse relations, aliases and any other accessible link.
        # There must be no edge at this entity in either direction.
        if any(i not in view.hidden and sid in (e.subject, e.obj)
               for i, e in enumerate(view.pool.facts)):
            continue
        option = pending_relation(trace, j, resolver, bank)
        if not option or outer_conflict(view, step, option["relation"], bank):
            continue
        if any(len(slot) != 1 for slot in slots[j+1:]):
            continue
        if any(outer_conflict(view, trace[k], slots[k][0], bank) for k in range(j+1,len(trace))):
            continue
        return dict(j=j, name=topic, sid=sid, candidates=[i for i, _ in evidence], **option)
    return None


def recompute(view, v, proposal, reader, fallback):
    """A previous guard remains authoritative if its input does not change."""
    j = proposal["j"]
    trace = v["trace"]
    if trace[j]["topic_entity"] != proposal["name"] or core.source(view,trace,j) != proposal["sid"]:
        raise ValueError("Stale entity")
    expansion = dict(j=j, order=[proposal["relation"]])
    attempt = core.run_branch(view, {"methods":{"v4":v}}, j, expansion, True, reader)
    path = attempt["path"]
    report = dict(proposal=proposal, stop=attempt["stop"], path=path, committed=False)
    if attempt["stop"] != "complete":
        return fallback, report
    if ([e["j"] for e in path] != list(range(j,len(trace))) or path[0]["src"] != "plain"
            or any(e["src"] not in ("plain","graph") for e in path)
            or any(e["name"] != prev["value"] for prev,e in zip(path,path[1:]))):
        raise ValueError("Incomplete recomputation")
    if any(absent(e["value"]) for e in path):
        report["stop"] = "invalid"
        return fallback, report
    if j < len(trace)-1 and key(path[-1]["name"]) == key(trace[-1]["topic_entity"]):
        report["stop"] = "same_terminal_input"
        return fallback, report
    report["committed"] = True
    return attempt["result"], report
