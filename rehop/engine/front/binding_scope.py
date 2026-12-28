"""Check the provenance of a proposed binding in a masked Memory.view.

No reference label, edit count, case ID, or new relation-specific rules.
A failed check requests an independent read. It never supplies an answer.
"""
import re
from controller import key
from core import decode


def words(x):
    return tuple(re.findall(r"[^\W_]+", key(x)))


def mention(text, name):
    n = len(name)
    return bool(n) and any(text[i:i+n] == name for i in range(len(text) - n + 1))


def initials(a, b):
    return len(a) == 1 and len(b) > 1 and a[0] == "".join(w[0] for w in b)


def proposed_edge(view, step):
    """A reader match is only a proxy. Multiple possible origins cannot identify an edge."""
    edges = []
    for fact in step['retrieved']:
        i = view.pool.text[fact]
        if i in view.hidden:
            raise ValueError('Masked evidence in proposal')
        edges.append(view.pool.facts[i])
    if step['fallback'] or not key(step['answer']):
        return None
    if step['phase1']['action'] != 'DEFER':
        return view.bound_fact(step)
    matched = [e for e in edges if key(e.value) == key(step['answer'])]
    return matched[0] if len(matched) == 1 else None


def assess(view, question, history, step):
    """Distinguish positive conflicts from uncertain name matches. No database expansion."""
    edge = proposed_edge(view, step)
    if edge is None:
        return None
    if step['phase1']['action'] == 'DEFER':
        # The reader never selected an edge. A matching name alone cannot
        # implicate a fact. Require the existing local slot to agree as well.
        slots = decode({'trace': [*history, step]})
        if slots[-1] != [edge.predicate]:
            return None
    topic = step['topic_entity']
    if history and key(history[-1]['answer']) != key(topic):
        return None
    active, subject = words(topic), words(edge.name)
    if not active or not subject:
        return None
    prev = view.bound_fact(history[-1]) if history else None
    sid = prev.obj if prev else view.identify(topic)
    # Do not confuse a repeated answer, incoming edge or a fully stated subject
    # with a new outgoing edge on a different entity.
    if (sid and sid in (edge.subject, edge.obj)) or active in (subject, words(edge.value)):
        return None
    task = words(step['subquestion'])
    if not mention(task, active) or mention(task, subject):
        return None
    if not history and (not mention(words(question), active) or mention(words(question), subject)):
        return None
    # A text answer may be a shortened name. Until a fact has actually
    # been bound on this path, keep expanded names available for linking.
    if history and mention(subject, active) and not any(
            view.bound_fact(t) is not None for t in history):
        return None
    if not sid:
        # No ID by itself proves nothing. Preserve unresolved abbreviations,
        # ambiguous names, and partial names produced by previous text reads.
        ids = {view.pool.facts[k].subject for k in view.pool.by_name.get(key(topic), ())
               if k not in view.hidden}
        if ids or view.pool.aliases.get(key(topic)) or initials(active, subject) or initials(subject, active):
            return None
        if not history and mention(subject, active):
            reason = 'partial_root'
        elif history and set(active).isdisjoint(subject):
            reason = 'unsupported_subject'
        else:
            return None
    else:
        reason = 'different_id'
    # Retry a unique direct alternative in the current
    # candidates, without adding facts or predicting another predicate.
    support = []
    for text in step['retrieved']:
        other = view.pool.facts[view.pool.text[text]]
        if sid and other.subject == sid and other.predicate == edge.predicate:
            support.append(text)
    if len(support) > 1:
        return None
    return dict(reason=reason, active=topic, active_id=sid, source=edge.name,
                source_id=edge.subject, edge=view.pool.text[edge.statement],
                original=step['answer'], action=step['phase1']['action'], support=support)


def terminal(view, question, trace, route):
    """The existing coordinator and endpoint guard have priority."""
    if not trace or route['protected'] or route['pick'] is not None or route['guard']:
        return None
    if route['stop'] != 'retain' or route['final'] != trace[-1]['answer']:
        return None
    return assess(view, question, trace[:-1], trace[-1])


def commit_terminal(outcome, review):
    """Never override a successful independent terminal subject decision."""
    if not review or not review.get('retry') or outcome['review']['choice'] is not None:
        return outcome['final']
    if outcome['final'] != review['original']:
        raise ValueError('Terminal retry refers to a different proposal')
    return review['retry']


def check_intermediate(pipe, view, question, history, step):
    """Run inside the existing generator before publishing an intermediate state."""
    from dataclasses import replace
    audit = assess(view, question, history, step)
    if not audit:
        return
    step['subject_check'] = audit
    reader = pipe.read(step['subquestion'], audit['support'])
    reply = None
    while True:
        try:
            request = reader.send(reply)
        except StopIteration as done:
            alt, fallback = done.value
            break
        reply = yield replace(request, optional=True)
        if reply is None:
            reader.close()
            audit['outcome'] = 'budget'
            return
    if not key(alt) or pipe.is_refusal(alt):
        audit['outcome'] = 'refusal'
        return
    # Even if text agrees, never propagate an object ID from a rejected edge.
    # Preserve the original evidence for audit, not as model-visible history.
    audit.update(retry=alt, outcome='confirmed_text' if key(alt) == key(step['answer']) else 'revised',
                 prior_action=step['phase1'], prior_retrieved=step['retrieved'])
    step.update(answer=alt, retrieved=list(audit['support']), fallback=fallback,
                phase1=dict(action='DEFER', reason='subject_review'))
