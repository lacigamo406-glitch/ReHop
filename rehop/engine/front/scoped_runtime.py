"""Only the deployed reasoning branches of the state-recovery V4 pipeline."""
import copy
import json
from runtime_p1 import (EairPipeline, EairRequest, predicate_options,
                        predicate_request, PredicateLookup, select_action)
from binding_scope import check_intermediate
from state_recovery import recover


class ScopedPipeline(EairPipeline):
    def reason(self, question, allowed_ids, trace, *, allowed, anchor, statements,
               state, subject_view):
        hop = self.hop
        entity_raw = yield EairRequest(([*copy.deepcopy(self.entity_prompt), {'role': 'user', 'content': f'Question: {question}'}],), 32, 'root')
        initial = hop.parse_initial_entity(entity_raw)
        plan_raw = yield EairRequest(([*copy.deepcopy(self.plan_prompt), {'role': 'user', 'content': f'Question: {question}'}],), 256, 'plan')
        hop_count, plan = hop.parse_hop_plan(plan_raw, max_allowed=10, original_question=question)
        if state is not None:
            state.update(initial_entity=initial, entity_raw=entity_raw, plan_raw=plan_raw,
                         hop_count=hop_count, plan=list(plan))
        answers = []
        attempted_anchor = False
        for t in range(1, hop_count + 1):
            resolved = hop.build_resolved_subquestion(question=question, hop_idx=t, hop_desc=plan[t-1],
                                                       prev_hop_answers=answers)
            entity = initial if t == 1 else answers[-1]
            matched = [i for i in allowed_ids if self.utils.entity_in_text(entity, self.texts[i])] if entity else []
            ids = self.retrieve(resolved, entity, t, matched, allowed_ids)
            anchor_event = None
            if anchor is not None and not attempted_anchor:
                subject = anchor.resolve(entity, question, first_subquestion=resolved) if t == 1 else anchor.resolve(entity)
                anchor_event = {'subject': subject, 'status': 'unlinked' if subject is None else 'no_additional_edge'}
                candidate_ids = anchor.candidates(subject, allowed, ids)
                if candidate_ids:
                    candidates, _ = self.utils.retrieve_facts(
                        resolved, fact_embs=self.embeddings, contriever=self.retriever,
                        tok=self.tokenizer, k=8, candidate_ids=candidate_ids,
                    )
                    known_keys = dict(predicate_options([self.texts[i] for i in ids], statements, allowed))
                    new_options = [(key, option) for key, option in
                                   predicate_options([self.texts[i] for i in candidates], statements, allowed)
                                   if key[0] == subject and key not in known_keys and len(allowed[key]) == 1]
                    if new_options:
                        attempted_anchor = True
                        picked = yield predicate_request(question, resolved, new_options, stage='anchor_verify')
                        answer, anchor_event = PredicateLookup.resolve(picked, new_options, subject, allowed)
                        if answer is not None:
                            edge = (*anchor_event['selected'], anchor_event['object'])
                            approved = next(i for i in candidates if edge in anchor.records[i])
                            ids = [*ids[:7], approved]
                            anchor_event['status'] = 'injected'
                            anchor_event['injected_fact'] = self.texts[approved]
                    else:
                        anchor_event['status'] = 'no_unique_relation_object'
            facts = [self.texts[i] for i in ids]
            action = None
            if getattr(self, 'select_evidence', False):
                if facts:
                    inputs = dict(original_question=question,initial_entity=initial,
                                  relation_plan=list(plan),hop_index=t,current_subquestion=resolved,
                                  current_entity=entity,prior_steps=[
                                      dict(subquestion=s['subquestion'], current_entity=s['topic_entity'],
                                           reader_answer=s['answer'],retrieved=s['retrieved']) for s in trace],
                                  candidate_facts=[dict(id=j,text=f) for j,f in enumerate(facts,1)])
                    req = [self.system,dict(role='user',content=json.dumps(inputs,ensure_ascii=False,separators=(',',':')))]
                    reply = yield EairRequest((req,),32,'phase1',optional=True)
                    action = select_action(reply,facts,self.objects,t,len(plan))
                else:
                    action = dict(action='DEFER',reason='empty')
            else:
                # Keep the common trace schema without consulting an evidence model.
                action = dict(action='DEFER', reason='disabled')
            if action and action['action'] in ('BIND','ANSWER'):
                answer, fallback = action['value'], False
            else:
                answer, fallback = yield from self.read(resolved, facts)
            step = {'subquestion': resolved, 'plan_subquestion': plan[t-1], 'hop_number': t,
                                'topic_entity': entity, 'answer': answer, 'retrieved': facts, 'fallback': fallback}
            if action is not None: step['phase1'] = action
            if subject_view is not None and t < hop_count:
                if anchor is not None:
                    yield from check_intermediate(self, subject_view, question, trace, step)
                yield from recover(self, subject_view, trace, step)
                answer = step['answer']
            answers.append(answer)
            if anchor_event is not None:
                step['strict_anchor'] = anchor_event
            trace.append(step)
        return (answers[-1], None) if answers and answers[-1] else (None, 'no_answer')
