"""Commit a changed suffix only when the next relation is unambiguous."""
import core
from controller import key
from continuity import propose, recompute


def same_entity(view, a, b):
    if key(a) == key(b):
        return True
    sid = view.identify(a)
    return sid is not None and sid == view.identify(b)


def repeated_slot(v, candidate):
    """An adjacent repetition could be a valid two-hop query or an
    oversplit plan. Leave either case to the original executor.
    """
    suffix = core.decode(v)[candidate["j"] + 1:]
    plan = [candidate["relation"]] + [s[0] for s in suffix if len(s) == 1]
    return len(plan) != len(suffix) + 1 or any(x == y for x, y in zip(plan, plan[1:]))


def apply(view, v, state, terminal, resolver, bank, make_reader, fallback):
    """Given a committed upstream prediction, optionally resolve an orphaned entity.

    The caller supplies the same masked view, reader and cumulative budget.
    The factory is lazy so that abstention cannot incur model calls.
    """
    proposal = propose(view, v, state, terminal, resolver, bank)
    cost = dict(state["cost"])
    if proposal is None:
        return fallback, None, cost
    if repeated_slot(v, proposal):
        return fallback, dict(proposal=proposal, path=[], stop="repeat_in_plan", committed=False), cost
    rd = make_reader()
    answer, audit = recompute(view, v, proposal, rd, fallback)
    if audit["committed"] and len(audit["path"]) > 1:
        start = proposal["j"]
        # A spelling variant is not a change of entity. Keep the previous
        # protected answer on any rejoin, including a resolved alias.
        for hop in audit["path"][:-1]:
            prior = v["trace"][hop["j"]]["answer"]
            if same_entity(view, prior, hop["value"]):
                reason = "same_entity" if hop["j"] == start else "same_downstream_entity"
                audit.update(stop=reason, committed=False)
                answer = fallback
                break
    return answer, audit, dict(rd.cost)
