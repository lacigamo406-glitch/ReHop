"""Check whether a DEFER result can be handed to the next step.

Inputs are the live, visible evidence, the frozen relation model and the
actual reader output. A reverse match is evidence of risk, not proof.
"""
import re
from dataclasses import replace

from controller import key
from core import decode, patterns
from gate import phrase, tokens


_NO_VALUE = re.compile(
    r"^(?:(?:not (?:provided|applicable|specified|stated|given|known|mentioned|found|available)"
    r"|no (?:answer|data|information)|cannot (?:determine|identify|answer)|unknown|n/a)\b"
    r"|(?:the |this )?(?:answer|information) (?:is |was )?not (?:provided|given|stated|available)\b)",
    re.I,
)


def absent(text):
    return not key(text) or bool(_NO_VALUE.match(key(text)))


def visible_evidence(view, step):
    values = []
    for text in step["retrieved"]:
        idx = view.pool.text[text]
        if idx in view.hidden:
            raise ValueError("Hidden evidence in handoff")
        values.append((idx, view.pool.facts[idx]))
    return values


def outer_conflict(view, step, relation, bank):
    """Veto an atomic rewrite of an embedded predicate when prior evidence
    supports a different explicit head in the outer noun phrase.
    This check never endorses the earlier answer as correct.
    """
    if relation not in patterns or relation not in bank:
        return False
    plan = phrase(step)
    mention = patterns[relation].search(plan)
    if not mention:
        return False
    head, sep, _ = plan[:mention.start()].partition(" of ")
    if not sep:
        return False
    words = set(tokens(head)) - {"a", "an", "the", "of", "is", "in", "to", "or", "on", "by", "for"}
    if words.intersection(tokens(bank[relation][2])):
        return False
    return any(
        edge.predicate in bank and edge.predicate != relation
        and key(edge.value) == key(step["answer"])
        and words.intersection(tokens(bank[edge.predicate][2]))
        for _, edge in visible_evidence(view, step)
    )


def propose(view, history, step, resolver, bank):
    """Check a nonterminal answer once, without altering the candidate list."""
    if (step["phase1"]["action"] != "DEFER" or not step["retrieved"]
            or "subject_check" in step or any("recovery" in prev for prev in history)):
        return None
    name, answer = step["topic_entity"], step["answer"]
    if absent(name) or (history and key(history[-1]["answer"]) != key(name)):
        return None
    edges = visible_evidence(view, step)
    previous = view.bound_fact(history[-1]) if history else None
    sid = previous.obj if previous else view.identify(name)
    slots = decode({"trace": [*history, step]})
    if len(slots[-1]) != 1:
        return None
    p = slots[-1][0]
    # A previous step may already have supplied this very relation.
    if (p not in bank or (history and (p in slots[-2] or (previous and previous.predicate == p)))
            or (sid and view.lookup(sid, p))):
        return None
    # An unlinked name must not let us displace a plausible positive match.
    if any(e.predicate == p and (not sid or e.subject == sid or e.obj == sid
           or key(e.value) == key(answer)) for _, e in edges):
        return None
    reverse = [idx for idx, e in edges if sid and e.obj == sid and e.subject != sid
               and e.predicate != p and key(e.name) == key(answer)]
    if absent(answer):
        why = "no_entity"
    elif key(name) == key(answer):
        why = "self_copy"
    elif reverse:
        why = "incoming_source"
    else:
        return None
    label, confidence = resolver.predict(phrase(step))
    if label != p or confidence < .5 or outer_conflict(view, step, p, bank):
        return None
    prompt = bank[p][1]
    if prompt.count("Alex") != 1:
        return None
    return dict(reason=why, topic=name, topic_id=sid, relation=p, confidence=confidence,
                original=answer, incoming=reverse, query=prompt.replace("Alex", name))


def recover(pipe, view, history, step):
    """Use the same reader, same budget and the current entity. No fallback
    text or stale candidate gets bound as graph evidence on a successful read.
    """
    resolver = getattr(pipe, "recovery_model", None)
    if resolver is None:
        return
    review = propose(view, history, step, resolver, pipe.recovery_bank)
    if not review:
        return
    step["recovery"] = review
    reader = pipe.read(review["query"], [])
    reply = None
    while True:
        try:
            request = reader.send(reply)
        except StopIteration as done:
            value, _ = done.value
            break
        reply = yield replace(request, optional=True)
        if reply is None:
            reader.close()
            review["outcome"] = "budget"
            return
    review["retry"] = value
    if absent(value) or pipe.is_refusal(value) or key(value) == key(step["topic_entity"]):
        review["outcome"] = "invalid"
        return
    if key(value) == key(step["answer"]):
        review["outcome"] = "confirmed"
        return
    review.update(outcome="revised", prior_retrieved=step["retrieved"],
                  prior_action=step["phase1"], prior_question=step["subquestion"],
                  prior_fallback=step["fallback"])
    step.update(answer=value, subquestion=review["query"], retrieved=[], fallback=False,
                phase1=dict(action="DEFER", reason="state_recovery"))
