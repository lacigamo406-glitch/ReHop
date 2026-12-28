"""Reader backends. A changed question never inherits an old answer."""
from collections import Counter

LIMITS = {"sequences": 20, "input_tokens": 32768, "output_tokens": 1024}


class Meter:
    def __init__(self, cost):
        self.cost = Counter({k: cost[k] for k in LIMITS})
        self.calls = 0
        self.misses = 0
        if not self.fits(0, 0, 0):
            raise ValueError("Base trajectory over budget")

    def fits(self, n, tokens, out):
        return all(
            self.cost[k] + add <= LIMITS[k] for k, add in zip(LIMITS, (n, tokens, out), strict=True)
        )

    def charge(self, n, tokens, out):
        if not self.fits(n, tokens, out):
            raise ValueError("Budget exceeded")
        self.cost.update(sequences=n, input_tokens=tokens, output_tokens=out)
        self.calls += 1


class CachedReader(Meter):
    """Only use the matching question's original EAIR trace, no other paraphrase.
    Bound tokens conservatively for older compressed logs without per-step costs.
    """

    def __init__(self, cost, baseline):
        super().__init__(cost)
        self.cache = {}
        self.max_in = baseline["cost"]["input_tokens"]
        if baseline["failure"]:
            return
        for step in baseline["trace"]:
            pair = (step["subquestion"], tuple(step["retrieved"]))
            value = (step["answer"], step["fallback"])
            if pair in self.cache and self.cache[pair] != value:
                self.cache[pair] = None
            else:
                self.cache[pair] = value

    def __call__(self, prompt, facts):
        result = self.cache.get((prompt, tuple(facts)))
        if result is None:
            self.misses += 1
            return None
        answer, fallback = result
        n = (2 if facts else 1) + int(fallback)
        if not self.fits(n, self.max_in, 64 * n):
            return None
        self.charge(n, self.max_in, 64 * n)
        self.calls += int(fallback)
        return answer


class LiveReader(Meter):
    """Use the existing EairPipeline.read and RunnerModel in the paired runtime."""

    def __init__(self, cost, pipe, runner, original_question=""):
        super().__init__(cost)
        self.pipe = pipe
        self.runner = runner
        self.original_question = original_question

    def checkpoint(self, j, desc, prefix, view):
        resolved = self.pipe.hop.build_resolved_subquestion(
            question=self.original_question,
            hop_idx=j + 1,
            hop_desc=desc,
            prev_hop_answers=list(prefix),
        )
        ids = tuple(i for i in range(len(self.pipe.texts)) if i not in view.hidden)
        matched = [i for i in ids if self.pipe.utils.entity_in_text(prefix[-1], self.pipe.texts[i])]
        retrieved = self.pipe.retrieve(resolved, prefix[-1], j + 1, matched, ids)
        if len(retrieved) > 8 or set(retrieved) & view.hidden:
            raise ValueError("Reader violated visibility or retrieval budget")
        return resolved, tuple(self.pipe.texts[i] for i in retrieved)

    def __call__(self, prompt, facts):
        gen = self.pipe.read(prompt, list(facts))
        reply = None
        while True:
            try:
                request = gen.send(reply)
            except StopIteration as end:
                answer, _ = end.value
                return None if not answer or self.pipe.is_refusal(answer) else answer
            strings = self.runner.eair_texts(request)
            size = sum(
                len(self.runner.tokenizer.encode(s, add_special_tokens=False)) for s in strings
            )
            if not self.fits(len(strings), size, len(strings) * request.max_tokens):
                gen.close()
                return None
            reply, n = next(iter(self.runner.generate_eair([request])))
            self.charge(len(strings), size, n)
