"""Retain evidence of a rejected binding for the existing conflict router.

The rejected evidence is visible to the conflict test only. All execution,
including the fallback path, uses the live trace after subject review.
"""
import policy_a as A
from state_recovery import outer_conflict


def pending_conflict(co, a, v, pick, protected):
    """Return the first reviewed conflict that passes the normal DTPJ gate."""
    if v.get('failure') or pick is not None or protected:
        return None
    tr = v['trace']
    for j, step in enumerate(tr[:-1]):
        check = step.get('subject_check')
        if not check or check.get('outcome') != 'revised':
            continue
        if step['phase1'].get('reason') != 'subject_review' or step['answer'] != check['retry']:
            raise ValueError('Subject review no longer matches the committed state')
        # Only this proposal is restored. Use the actual prefix, never a
        # synthetic continuation containing a rejected subject.
        view = A.e.views[a['id']]
        original = dict(step, answer=check['original'], retrieved=check['prior_retrieved'],
                        phase1=check['prior_action'], fallback=False)
        original.pop('subject_check')
        if check['edge'] in view.hidden or any(
                view.pool.text[text] in view.hidden for text in original['retrieved']):
            raise ValueError('Hidden evidence in subject review')
        prefix = dict(v, trace=tr[:j] + [original], answer=original['answer'])
        slots = A.decode(prefix)
        conflict = next((b for b in A.enumerate_conflicts(prefix, view) if b['j'] == j), None)
        if conflict is None or conflict['edge'] != check['edge']:
            continue
        hints = co.hints(prefix['trace'], slots)
        option = A.inspect(a, prefix, view, conflict, slots, hints, co.counts)
        decision = A.route(a, prefix, dict(arms={'source': 'A'}, options=[option]))
        if decision == str(j):
            return dict(kind='conflict', j=j, order=slots[j])
    return None


def try_recompute(a, v, out, pending, reader):
    """Give a complete DTPJ suffix priority while keeping a full fallback."""
    if (not pending or out['protected'] or out['guard'] or out['pick'] is not None
            or out['stop'] != 'retain' or v.get('failure')):
        return False
    j = pending['j']
    step = v['trace'][j]
    check = step['subject_check']
    if (pending['kind'] != 'conflict' or j < 0 or j >= len(v['trace']) - 1
            or check['outcome'] != 'revised' or check['retry'] != step['answer']
            or pending['order'] != A.decode(v)[j]):
        raise ValueError('Invalid conflict handoff')
    # The regular executor uses the vetted prefix and asks each downstream
    # question again. The same reader charges both routes against one budget.
    last = A.decode(v)[-1]
    if len(last) == 1 and outer_conflict(A.e.views[a['id']], v['trace'][-1], last[0], A.core.bank):
        out['priority_review'] = dict(proposal=pending, edge=check['edge'],
                                      stop='unresolved_head', path=[], committed=False)
        return False
    answer, result = A.execute(a, v, pending, reader)
    path = result['path']
    audit = dict(proposal=pending, edge=check['edge'], stop=result['stop'],
                 path=path, committed=False)
    out['priority_review'] = audit
    if result['stop'] != 'complete':
        return False
    if ([z['j'] for z in path] != list(range(j, len(v['trace'])))
            or path[0]['name'] != step['topic_entity']
            or any(z['name'] != prev['value'] for prev, z in zip(path, path[1:]))
            or not A.key(answer) or answer != path[-1]['value']):
        raise ValueError('Incomplete or stale conflict path')
    if A.key(path[0]['value']) in (A.key(check['original']), A.key(step['answer'])):
        audit['stop'] = 'unchanged_or_rejected'
        return False
    # A staged terminal retry belongs to the former suffix only.
    out.pop('subject_check', None)
    audit['committed'] = True
    out.update(pick=pending, answer=answer, final=answer, path=path, stop='complete')
    return True
