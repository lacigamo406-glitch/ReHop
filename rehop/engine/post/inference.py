"""Batch adapter for the existing DTPJ worker after post_gpu and optional search.

Load with the configured policy_a and an initialized model/reader pipeline.
No intermediate 211/215/221 predictions, reference files or score inputs.
"""
from dependency import resolve


def _by_wording(rows):
    result = {}
    for row in rows:
        key = (row["c"], row["i"])
        if key in result:
            raise ValueError("Duplicate wording")
        result[key] = row
    return result


def run(front, states, reviews, policy, reader_factory, *, use_uniform=True):
    """Yield results in front order. Pass reviews=None to omit terminal search.

    reader_factory(question, cost) creates the existing metered LiveReader.
    Models and the masked policy graph must already be configured by the caller.
    """
    by_key = _by_wording(states)
    terminal = _by_wording(reviews) if reviews is not None else None
    if terminal is not None and terminal.keys() != by_key.keys():
        raise ValueError("Unpaired terminal reviews")
    co = policy.Coordinator(None)
    for case in front:
        c = case["case_id"]
        for i, item in enumerate(case["questions"]):
            key = (c, i)
            if key not in by_key:
                raise ValueError("Duplicate or unpaired front wording")
            prior = by_key.pop(key)
            review = terminal[key] if terminal is not None else None
            question = item["question"]
            answer = resolve(
                policy.e.views[c],
                question,
                item["methods"]["v4"],
                prior,
                review,
                co,
                lambda cost: reader_factory(question, cost),
                use_uniform=use_uniform,
            )
            yield dict(c=c, i=i, **answer)
    if by_key:
        raise ValueError("Unpaired inference states")
