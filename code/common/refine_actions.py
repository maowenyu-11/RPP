"""Structured extraction of the paper-described RPP+ sentence refinement.

Only the extracted instruction enters the recommender. Full refiner replies
remain in the trace, including any invalid structured replies. Historical
RPP+ settings were not published; this explicit reconstruction preserves
the native recommendation settings and source BERT/PCA action embeddings.
"""
import ast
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

    def prepare(self, model, dialogs, prompt_metadata, round_no):
        import numpy as np
        import torch
        lists = {name: eval(compile(ast.Expression(node), '<source-action-list>', 'eval'),
                            {'self': model}) for name, node in self.parts[model.dataset_name].items()}
        selected, missing = [], []
        for record in prompt_metadata:
            actions = record['actions']
            parts = [lists['prompt_0_'][actions[1]], lists['prompt_3_'][actions[2]],
                     lists['prompt_4_'][actions[3]]]
            selected.append(parts)
            for text in parts:
                if text.strip() and text not in self.cache and text not in missing:
                    missing.append(text)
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
                           'implementation_version': 4,
                           'contains_user_history_or_candidates_or_labels': False}
                    # Save replies before validation so failures cannot disappear.
                    with (self.bundle / 'refinement-raw-trace.jsonl').open('a') as f:
                        f.write(json.dumps(raw) + '\n')
                    refined, parsing = extract_sentence(response)
                    entry = {**raw, 'refined_sentence': refined + '\n', 'extraction': parsing,
                             'refiner': 'same frozen native LLaMA-2-7B-chat'}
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
                             'source_action_embedding_preserved': True, 'refinement_implementation_version': 4})
        return result, metadata
