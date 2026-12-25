"""Constraint-checked reconstruction of RPP+ sentence refinement.

Only the extracted instruction enters the recommender. Full refiner replies
remain in the trace, including any invalid structured replies. Historical
RPP+ settings were not published; this explicit reconstruction preserves
the native recommendation settings and source BERT/PCA action embeddings.
"""
import ast
from collections import Counter
import json
from pathlib import Path
import random
import re

QUESTION = 'Please refine this sentence to effectively prompt LLMs for recommendations'
SYSTEM = ('You edit recommendation instructions. Rewrite the supplied instruction while '
          'preserving its purpose and every explicit constraint. Keep all numbers, required '
          'output formats and references to supplied candidates and history. Do not invent '
          'user preferences, item names, examples or placeholders. Return only a JSON object '
          'with one string field "refined_sentence". Do not include explanations, alternatives '
          'or markdown. The field must contain the rewritten instruction itself.')


def constraint_violations(original, proposed, kind):
    """Conservative checks on instruction text only, never outcomes or labels.

    These rules detect known task drift; they are not a semantic equivalence
    proof. Uncertain rewrites fall back to the exact original action sentence.
    """
    source, target = original.lower(), proposed.lower()
    errors = []
    if not proposed.strip():
        errors.append('empty_instruction')
    if Counter(re.findall(r'\d+', source)) != Counter(re.findall(r'\d+', target)):
        errors.append('changed_numbers')
    if re.search(r'\[[^\]]+\]|\{[^}]+\}|<[^>]+>', proposed):
        errors.append('invented_placeholder')
    if re.search(r'\b(?:for example|such as|e\.g\.|including:)', target):
        errors.append('invented_item_example')
    # Extra criteria/data are not available to these action sentences.
    extra = [r'\bgenres?\b', r'\bdirectors?\b', r'\bactors?\b', r'\bratings?\b',
             r'\breviews?\b', r'\bmarket\b', r'\btrends?\b', r'\bsearch\b',
             r'\bprofile\b', r'\battributes?\b', r'\bcategories\b', r'\bllm\b',
             r'\byears?\b', r'\bfilm industry\b', r'\bbrief description\b']
    if any(re.search(pattern, target) and not re.search(pattern, source) for pattern in extra):
        errors.append('introduced_unsupplied_criteria')
    if re.search(r'\b(?:my|i)\b', source) and re.search(
            r'\byour (?:\w+\s+){0,3}(?:preferences?|history|records|ratings|interests?)\b', target):
        errors.append('changed_user_perspective')
    if re.search(r'\bonly\b', source) and not re.search(r'\b(?:only|exclusively|solely)\b', target):
        errors.append('dropped_only_constraint')
    if kind == 'role':
        # A role declaration must not become an additional recommendation task.
        if re.search(r'\b(?:please|recommend|suggest|provide|output|return|list|checking)\b', target):
            errors.append('role_became_new_task')
        if not re.search(r'^(?:you (?:are|can)|act as|as (?:a|an))\b', target):
            errors.append('lost_role_declaration')
        if len(proposed.split()) > max(20, 2 * len(original.split())):
            errors.append('role_expanded_into_content')
    elif kind == 'reasoning':
        if re.search(r'\brank\b', source) and not re.search(r'\brank\b', target):
            errors.append('lost_ranking_task')
        if 'my' in source.split() and not re.search(r'\bmy\b', target):
            errors.append('lost_user_reference')
        if re.search(r'\b(?:history|records)\b', source) and not re.search(r'\b(?:history|records)\b', target):
            errors.append('lost_history_reference')
        for pattern, name in [(r'\binfer(?:red)?\b', 'inference'),
                              (r'\bupdat(?:e|ing|ed)\b', 'update'),
                              (r'\bsimilarity\b', 'similarity')]:
            if re.search(pattern, source) and not re.search(pattern, target):
                errors.append('lost_' + name + '_instruction')
        if re.search(r'step.by.step', source) and not re.search(r'step.by.step', target):
            errors.append('lost_step_by_step_instruction')
        if 'highest to lowest' in source and 'highest to lowest' not in target:
            errors.append('lost_ranking_direction')
    elif kind == 'output':
        if not re.search(r'\branking (?:results|recommendations)\b', target):
            errors.append('lost_ranking_output')
        if 'order numbers' in source and not re.search(r'\b(?:order numbers|numbered)\b', target):
            errors.append('dropped_order_numbers')
        if 'line break' in source and not re.search(r'\b(?:line breaks?|separate lines|newlines?)\b', target):
            errors.append('dropped_line_breaks')
        if ('just output' in source or "don't need a lot of text" in source) and not re.search(
                r'\b(?:only|just|no extra|nothing else|without (?:any )?(?:extra|additional))\b', target):
            errors.append('dropped_output_only_constraint')
        if 'do not explain' in source and not re.search(
                r'(?:do not|don.t|no|without) (?:any )?(?:explain|explanation)', target):
            errors.append('dropped_no_explanation_constraint')
        if 'any other words' in source and not re.search(
                r'(?:no|without|do not include) (?:any )?(?:other|extra|additional) (?:words|text)', target):
            errors.append('dropped_no_extra_words_constraint')
        for marker in ['x.movie name', 'x.product name', 'x is the order number']:
            if marker in source and marker not in target:
                errors.append('changed_explicit_output_format')
    else:
        raise ValueError('Unknown action type: ' + kind)
    return list(dict.fromkeys(errors))


def validate_entry(raw, kind, origin):
    original = raw['original_sentence']
    try:
        proposed, parsing = extract_sentence(raw['response'])
        errors = constraint_violations(original, proposed, kind)
    except ValueError as exc:
        proposed, parsing, errors = None, {}, ['invalid_response_format']
    return {**raw, 'source_implementation_version': raw.get('implementation_version'),
            'implementation_version': 5, 'proposed_sentence': proposed,
            'refined_sentence': original if errors else proposed.strip() + '\n',
            'action_type': kind, 'accepted': not errors,
            'fallback_to_original': bool(errors), 'rejection_reasons': errors,
            'extraction': parsing, 'proposal_origin': origin,
            'validation_uses_test_labels_or_scores': False,
            'refiner': 'same frozen native LLaMA-2-7B-chat'}


def extract_sentence(response):
    """Extract one JSON string; never insert the surrounding model commentary."""
    text = response['generation']['content'].strip()
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != '{':
            continue
        try:
            value, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and set(value) == {'refined_sentence'}:
            sentence = value['refined_sentence']
            if isinstance(sentence, str) and sentence.strip() and len(sentence) <= 2000:
                return sentence.strip(), {'surrounding_text_discarded': bool(text[:index].strip() or text[index+end:].strip()),
                                          'format': 'one JSON string field'}
    # Native 7B can return a single quoted instruction instead of JSON.
    # Accept that same explicitly delimited instruction, without its explanation.
    quoted = re.findall(r'(?m)^\s*["“](.+?)["”]\s*$', text)
    if len(quoted) == 1 and quoted[0].strip() and len(quoted[0]) <= 2000:
        return quoted[0].strip(), {'surrounding_text_discarded': True, 'format': 'single standalone quoted instruction'}
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    candidates = [p for p in paragraphs if re.match(r'^(?:You are |Please |Rank |Output |Return |Act as )', p)
                  and len(p) <= 2000 and not re.search(r'(?m)^\s*\d+[.)]', p)]
    if len(candidates) == 1:
        return candidates[0], {'surrounding_text_discarded': len(paragraphs) > 1,
                               'format': 'single standalone imperative paragraph'}
    raise ValueError('No single unambiguous refined instruction; raw reply archived')


class Refiner:
    def __init__(self, generator, source, bundle):
        self.generator, self.bundle = generator, bundle
        self.cache = {}
        tree = ast.parse((source / 'model/rl_2.py').read_text())
        lists = {name: [] for name in ['prompt_0_', 'prompt_3_', 'prompt_4_']}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in lists:
                        lists[target.id].append((node.lineno, node.value))
        self.parts = {dataset: {name: sorted(values, key=lambda x: x[0])[i][1]
                     for name, values in lists.items()}
                     for i, dataset in enumerate(['ml-1m', 'lastfm', 'Games'])}
        suite = json.loads((bundle / 'SUITE.json').read_text())
        self.require_cached_proposals = suite.get('RPP_plus_implementation', {}).get('require_cached_proposals', False)
        self.cached_proposals = {}
        cached = suite.get('RPP_plus_implementation', {}).get('cached_proposal_trace')
        if cached:
            for line in Path(cached).read_text().splitlines():
                entry = json.loads(line)
                text = entry['original_sentence']
                assert text not in self.cached_proposals, 'Duplicate archived proposal'
                self.cached_proposals[text] = entry

    def prepare(self, model, dialogs, prompt_metadata, round_no):
        import numpy as np
        import torch
        lists = {name: eval(compile(ast.Expression(node), '<source-action-list>', 'eval'),
                            {'self': model}) for name, node in self.parts[model.dataset_name].items()}
        selected, missing, kinds = [], [], {}
        for record in prompt_metadata:
            actions = record['actions']
            parts = [lists['prompt_0_'][actions[1]], lists['prompt_3_'][actions[2]],
                     lists['prompt_4_'][actions[3]]]
            selected.append(parts)
            for text, kind in zip(parts, ['role', 'reasoning', 'output']):
                if text.strip():
                    assert text not in kinds or kinds[text] == kind
                    kinds[text] = kind
                if text.strip() and text not in self.cache and text not in missing:
                    missing.append(text)
        uncached = []
        for text in missing:
            if text in self.cached_proposals:
                entry = validate_entry(self.cached_proposals[text], kinds[text],
                                       'archived_v4_raw_proposal; no new refiner inference')
                entry['validated_round'] = round_no
                self.cache[text] = entry
                with (self.bundle / 'refinement-trace.jsonl').open('a') as f:
                    f.write(json.dumps(entry) + '\n')
            else:
                uncached.append(text)
        missing = uncached
        if self.require_cached_proposals:
            assert not missing, 'Controlled comparison requires an archived proposal for every selected sentence'
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        try:
            for start in range(0, len(missing), model.api_batch):
                texts = missing[start:start + model.api_batch]
                requests = [[{'role': 'system', 'content': SYSTEM},
                             {'role': 'user', 'content': QUESTION + '\n\n' + text}] for text in texts]
                responses = self.generator.chat_completion(requests, max_gen_len=256, temperature=.6, top_p=.9)
                assert len(responses) == len(texts)
                for text, request, response in zip(texts, requests, responses):
                    raw = {'original_sentence': text, 'request': request, 'response': response,
                           'created_round': round_no, 'max_gen_len': 256, 'temperature': .6, 'top_p': .9,
                           'implementation_version': 5,
                           'contains_user_history_or_candidates_or_labels': False}
                    # Save replies before validation so failures cannot disappear.
                    with (self.bundle / 'refinement-raw-trace.jsonl').open('a') as f:
                        f.write(json.dumps(raw) + '\n')
                    entry = validate_entry(raw, kinds[text], 'new_native_refiner_reply')
                    entry['validated_round'] = round_no
                    self.cache[text] = entry
                    with (self.bundle / 'refinement-trace.jsonl').open('a') as f:
                        f.write(json.dumps(entry) + '\n')
        finally:
            random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
            torch.cuda.set_rng_state_all(rng[3])
        result, metadata = [], []
        for dialog, parts in zip(dialogs, selected):
            original = dialog[0]['content']
            role, reasoning, output = parts
            assert original.startswith(role) and original.endswith(reasoning + output)
            fixed_data = original[len(role):len(original) - len(reasoning + output)]
            refined_parts = [self.cache[p]['refined_sentence'] if p.strip() else p for p in parts]
            refined = refined_parts[0] + fixed_data + refined_parts[1] + refined_parts[2]
            result.append([{'role': 'user', 'content': refined}])
            metadata.append({'original_prompt': dialog, 'refinements': [self.cache[p] for p in parts if p.strip()],
                             'fixed_history_and_candidate_text_preserved': True,
                             'source_action_embedding_preserved': True, 'refinement_implementation_version': 5,
                             'refinement_uses_test_labels_or_scores': False})
        return result, metadata
