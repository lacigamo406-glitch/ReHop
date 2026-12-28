"""Local BF16 EAIR reader and retrieval. No evaluation labels or reference chains."""
import copy
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

EAIR = Path(__file__).resolve().parent / 'EAIR'
MAX_SEQUENCES, MAX_INPUT, MAX_OUTPUT = 20, 32768, 1024


def normalize(value):
    return ' '.join(value.casefold().split()).rstrip('.')


def load_tokenizer(model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True, padding_side='left')
    config = json.loads((Path(model) / 'config.json').read_text())
    tok._scopemem_mistral = config.get('model_type') == 'mistral'
    if tok.eos_token_id is None:
        raise ValueError('Tokenizer has no end-of-sequence token')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template:
        raise ValueError('Missing native chat template for ' + str(model))
    return tok


def render(tok, messages):
    """Mistral requires user/assistant alternation. Keep all prompt contents."""
    if getattr(tok, '_scopemem_mistral', False) and messages[0]['role'] == 'system':
        head, *rest = messages
        content = head['content']
        if rest:
            if rest[0]['role'] != 'user':
                raise ValueError('Expected user turn after system prompt')
            content += '\n\n' + rest.pop(0)['content']
        messages = [{'role':'user', 'content':content}, *rest]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@dataclass(frozen=True)
class EairRequest:
    messages: tuple
    max_tokens: int
    stage: str
    optional: bool = False
    choices: tuple = ()


def predicate_options(facts, statements, allowed=None):
    options = {}
    for fact in facts:
        for (subject, relation, obj), statement, label in statements.get(fact, ()):
            key = (subject, relation)
            if allowed is None or obj in allowed.get(key, ()):
                option = options.setdefault(key, (statement, {}))
                option[1].setdefault(obj, label)
    return list(options.items())


def predicate_request(question, subquestion, options, stage='predicate_choice'):
    menu = '\n'.join(f'{i}. {statement} [OBJECT]'
                     for i, (_, (statement, _)) in enumerate(options, 1))
    prompt = (f'Original question: {question}\nCurrent subquestion: {subquestion}\n'
              'Choose the statement whose missing object directly answers the current subquestion. '
              'Match the subject and the relationship being asked. Reply with only its option number. '
              'If none matches, reply with 0.\n' + menu)
    return EairRequest(([{'role': 'user', 'content': prompt}],), 12, stage)


def parse_predicate_choice(response, options):
    match = re.fullmatch(r'(?:option\s*[:=]?\s*)?(\d+)\.?', response.strip(), re.I)
    choice = int(match[1]) if match else 0
    return options[choice - 1] if 0 < choice <= len(options) else (None, None)


class PredicateLookup:
    def __init__(self, statements, aliases):
        self.statements = statements
        self.subject_ids = defaultdict(set)
        for entity, labels in aliases.items():
            for label in labels:
                self.subject_ids[normalize(label)].add(entity)

    def subject(self, entity, subject_hint=None):
        subjects = self.subject_ids.get(normalize(entity), ()) if entity else ()
        if len(subjects) == 1:
            return next(iter(subjects))
        if subject_hint is not None and (not subjects or subject_hint in subjects):
            return subject_hint
        return None

    def eligible(self, entity, facts, allowed, subject_hint=None):
        subject = self.subject(entity, subject_hint)
        if subject is None:
            return None, []
        options = predicate_options(facts, self.statements, allowed)
        if sum(key[0] == subject for key, _ in options) < 2:
            return None, []
        return subject, options

    @staticmethod
    def resolve(response, options, subject, allowed):
        key, option = parse_predicate_choice(response, options)
        decision = {'subject': subject, 'selected': key, 'choice_text': response}
        if key is None:
            return None, dict(decision, status='abstained')
        if key[0] != subject:
            return None, dict(decision, status='subject_mismatch')
        _, objects = option
        if len(objects) != 1 or len(allowed[key]) != 1:
            return None, dict(decision, status='ambiguous_object')
        obj, answer = next(iter(objects.items()))
        return answer, dict(decision, status='applied', object=obj)


def generated_length(tokens, eos_ids):
    """Count through the first EOS, never count padding from longer batch members."""
    return next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), len(tokens))


def completion_constraint(tokenizer, choices, prompt_length):
    sequences = [tuple(tokenizer.encode(text, add_special_tokens=False)) for text in choices]
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError('Empty constrained completion')
    eos = tokenizer.eos_token_id

    def allowed(batch_id, input_ids):
        prefix = tuple(input_ids.tolist()[prompt_length:])
        next_ids = {sequence[len(prefix)] for sequence in sequences
                    if sequence[:len(prefix)] == prefix and len(sequence) > len(prefix)}
        if prefix in sequences:
            next_ids.add(eos)
        # Finished rows may be padded while another row completes.
        return sorted(next_ids) if next_ids else [eos]

    return allowed


class RunnerModel:
    def __init__(self, model, seed, precision='bf16', gpu_memory_limit_mib=None):
        import torch
        from transformers import AutoModelForCausalLM, set_seed
        if precision != 'bf16':
            raise ValueError('Only the formal BF16 configuration is enabled')
        self.device, self.torch = 'cuda', torch
        torch.set_num_threads(4)
        set_seed(seed)
        if gpu_memory_limit_mib is not None:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(gpu_memory_limit_mib * 2**20 / total, 1.0), 0)
        self.tokenizer = load_tokenizer(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.bfloat16, local_files_only=True, device_map={'': 0},
        ).eval()
        if self.model.generation_config.eos_token_id is None:
            self.model.generation_config.eos_token_id = self.tokenizer.eos_token_id
        if next(self.model.parameters()).dtype != torch.bfloat16:
            raise ValueError('Reader is not in BF16')

    def render(self, messages):
        return render(self.tokenizer, messages)

    def choice_id(self, text):
        tok = self.tokenizer
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            i = ids[0]
        else:
            i = tok.convert_tokens_to_ids(text)
        if i is None or i == tok.unk_token_id or tok.decode([i]).strip() != text:
            raise ValueError('No unambiguous token for choice ' + repr(text))
        return i

    def eair_texts(self, request):
        return [self.render(m) for m in request.messages]

    def generate_eair(self, requests):
        from transformers import LogitsProcessor, LogitsProcessorList

        class BatchedECD(LogitsProcessor):
            def __call__(self, input_ids, scores):
                evidence, plain = scores[0::2].float(), scores[1::2].float()
                mixed = (1 + 0.3) * evidence - 0.3 * plain
                return mixed.repeat_interleave(2, dim=0).to(scores.dtype)

        pair = len(requests[0].messages) == 2
        inputs = self.tokenizer([text for r in requests for text in self.eair_texts(r)],
                                padding=True, add_special_tokens=False, return_tensors='pt').to(self.device)
        constraints = {}
        choices = requests[0].choices
        if choices:
            if pair or any(request.choices != choices for request in requests):
                raise ValueError('Constrained route batch has incompatible requests')
            trie = completion_constraint(self.tokenizer, choices, inputs['input_ids'].shape[1])
            constraints['prefix_allowed_tokens_fn'] = trie
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=requests[0].max_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                **constraints,
                logits_processor=LogitsProcessorList([BatchedECD()]) if pair else None,
            )[:, inputs['input_ids'].shape[1]:]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        length = [generated_length(tokens, eos) for tokens in output.tolist()]
        texts = self.tokenizer.batch_decode(output[::2] if pair else output, skip_special_tokens=True)
        if pair:
            length = [a + b for a, b in zip(length[::2], length[1::2])]
        return zip((s.strip() for s in texts), length)


class EairPipeline:
    def __init__(self, retriever, edit_records):
        from transformers import AutoModel, AutoTokenizer

        sys.path.insert(0, str(EAIR))
        import hop
        import utils
        from main import is_refusal_response

        self.hop, self.utils, self.is_refusal = hop, utils, is_refusal_response
        self.entity_prompt = utils.load_json(str(EAIR / 'prompt/q_entity_extract.json'))
        self.plan_prompt = utils.load_json(str(EAIR / 'prompt/hop_plan.json'))
        self.qa = utils.load_json(str(EAIR / 'prompt/qa_prompt.json'))
        self.examples = '\n\n'.join(f"Q: {e['Q']}\nA: {e['A']}" for e in self.qa['examples'])
        self.retriever = AutoModel.from_pretrained(retriever, local_files_only=True).cuda().eval()
        self.tokenizer = AutoTokenizer.from_pretrained(retriever, local_files_only=True)
        self.texts = list(edit_records)
        self.embeddings = utils.get_sent_embeddings(self.texts, self.retriever, self.tokenizer, BSZ=64)

    def retrieve(self, resolved, entity, hop_idx, matched, allowed_ids):
        if not allowed_ids or (hop_idx == 1 and entity and not matched):
            return []
        ids, _ = self.utils.retrieve_facts(
            resolved, fact_embs=self.embeddings, contriever=self.retriever,
            tok=self.tokenizer, k=8, candidate_ids=list(matched or allowed_ids),
        )
        return ids

    def read(self, resolved, facts):
        plain = [{'role': 'system', 'content': self.qa['template_no'].format(examples_block=self.examples, question=resolved)}]
        if facts:
            evidence = [{'role': 'system', 'content': self.qa['template_ctx'].format(
                evidence_block=self.utils.format_evidence_block(facts), examples_block=self.examples, question=resolved)}]
            response = yield EairRequest((evidence, plain), 64, 'ecd')
        else:
            response = yield EairRequest((plain,), 64, 'parametric')
        answer = self.hop.extract_answer(response)
        fallback = bool(facts and self.is_refusal(answer))
        if fallback:
            response = yield EairRequest((plain,), 64, 'fallback')
            answer = self.hop.extract_answer(response)
        return answer, fallback

    def reason(self, question, allowed_ids, trace, state=None):
        """Original EAIR baseline. No extra evidence, decisions, or graph rewrites."""
        hop = self.hop
        entity_raw = yield EairRequest(([*copy.deepcopy(self.entity_prompt), {'role': 'user', 'content': f'Question: {question}'}],), 32, 'root')
        initial = hop.parse_initial_entity(entity_raw)
        plan_raw = yield EairRequest(([*copy.deepcopy(self.plan_prompt), {'role': 'user', 'content': f'Question: {question}'}],), 256, 'plan')
        hop_count, plan = hop.parse_hop_plan(plan_raw, max_allowed=10, original_question=question)
        if state is not None:
            state.update(initial_entity=initial, entity_raw=entity_raw, plan_raw=plan_raw,
                         hop_count=hop_count, plan=list(plan))
        answers = []
        for t in range(1, hop_count + 1):
            resolved = hop.build_resolved_subquestion(question=question, hop_idx=t, hop_desc=plan[t-1],
                                                       prev_hop_answers=answers)
            entity = initial if t == 1 else answers[-1]
            matched = [i for i in allowed_ids if self.utils.entity_in_text(entity, self.texts[i])] if entity else []
            ids = self.retrieve(resolved, entity, t, matched, allowed_ids)
            facts = [self.texts[i] for i in ids]
            answer, fallback = yield from self.read(resolved, facts)
            step = {'subquestion': resolved, 'plan_subquestion': plan[t-1], 'hop_number': t,
                                'topic_entity': entity, 'answer': answer, 'retrieved': facts, 'fallback': fallback}
            answers.append(answer)
            trace.append(step)
        return (answers[-1], None) if answers and answers[-1] else (None, 'no_answer')


def select_action(reply,facts,objects,t,n):
    def abstain(why):return dict(action='DEFER',reason=why)
    if reply is None:return abstain('budget')
    try: choice=json.loads(reply)
    except (TypeError,ValueError):return abstain('format')
    if choice=={'action':'DEFER'}:return abstain('model')
    if not isinstance(choice,dict) or set(choice)!={'action','fact_id'}:return abstain('format')
    if choice['action']!=('ANSWER' if t==n else 'BIND'):return abstain('plan_conflict')
    i=choice['fact_id']
    if type(i)!=int or not 1<=i<=len(facts):return abstain('id')
    values=objects[facts[i-1]]
    if len(values)!=1:return abstain('ambiguous')
    return dict(**choice,value=next(iter(values)))
