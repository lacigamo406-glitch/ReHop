"""Pilot only. Independent from diagnostics, model weights, gold and case identifiers."""
from collections.abc import Iterable, Mapping

def normalize(s: str | None) -> str:
    return ' '.join((s or '').casefold().split()).rstrip('.')

def needs_plain_retry(route: Mapping, trace: list[dict], object_values: Iterable[str]) -> bool:
    """Check at the endpoint, after the coordinator. Keep existing budget checks in the reader."""
    if not trace or route.get('protected',True) or route.get('pick') is not None or route.get('stop') != 'retain':
        return False
    t=trace[-1]
    if t['phase1']['action']!='DEFER' or t['fallback'] or not t['retrieved']:
        return False
    values=list(object_values)
    if len(values)!=len(t['retrieved']) or not all(normalize(s) for s in values):
        return False
    if t['answer']!=route['answer']:
        return False
    return normalize(t['answer']) not in {normalize(s) for s in values}

def commit(original: str, retry: Mapping) -> str:
    """No score- or label-based best-of-two selection."""
    if retry.get('stop')=='complete' and normalize(retry.get('answer')):
        return retry['answer']
    return original
