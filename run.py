"""Run the archived evaluation setting on a GPU worker, with external frozen models."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent


def hydrate(value, bundle, args):
    if isinstance(value, dict):
        return {hydrate(k, bundle, args): hydrate(v, bundle, args) for k, v in value.items()}
    if isinstance(value, list):
        return [hydrate(v, bundle, args) for v in value]
    if isinstance(value, str):
        for token, replacement in [('@@ROOT@@', ROOT), ('@@BUNDLE@@', bundle),
                                   ('@@LLAMA@@', args.llama), ('@@TOKENIZER@@', args.tokenizer),
                                   ('@@BERT@@', args.bert)]:
            value = value.replace(token, str(replacement))
    return value


def generator(args):
    import torch
    if not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('One GPU worker is required')
    torch.set_num_threads(4)
    original = torch.load
    def load(*a, **kw):
        kw.setdefault('weights_only', False)
        return original(*a, **kw)
    torch.load = load
    sys.path.insert(0, str(ROOT / 'code'))
    from llama import Llama
    model = Llama.build(str(args.llama), str(args.tokenizer), 1024, 50)
    torch.set_default_tensor_type(torch.FloatTensor)
    model.model.eval().requires_grad_(False)
    return model




def copy_dataset(assets, destination, config):
    destination.mkdir(parents=True, exist_ok=False)
    prefix = assets.rstrip('/') + '/'
    copied = 0
    for original, canonical in config['dataset_files'].items():
        if original.startswith(prefix):
            target = destination / original[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / canonical, target)
            copied += 1
    if copied == 0:
        raise ValueError('No dataset files for the requested asset group')


def copy_code(assets, destination, config):
    destination.mkdir(parents=True, exist_ok=False)
    prefix = assets.rstrip('/') + '/'
    copied = 0
    for original, canonical in config['code_files'].items():
        if original.startswith(prefix):
            target = destination / original[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / canonical, target)
            copied += 1
    if copied == 0:
        raise ValueError('No code files for the requested experiment')


def install_backbone(args, config, destination):
    if args.backbone is None or not args.backbone.is_file():
        raise ValueError('Actor evaluation requires a separately trained compatible checkpoint via --backbone')
    expected = config['external_backbones'][args.dataset]
    shutil.copyfile(args.backbone, destination / expected['filename'])


def actors(args, config):
    if args.bert is None or not args.bert.is_dir():
        raise ValueError('--bert must point to the frozen BERT snapshot')
    run = next(r for r in config['runs'] if r['dataset'] == args.dataset and r['method'] == args.method)
    bundle = args.output.resolve()
    copy_code(run['code'], bundle, config)
    source = bundle / 'RPP'
    copy_dataset(run['dataset_assets'], source / 'dataset', config)
    shutil.copytree(ROOT / run['weight_assets'], source / 'saved')
    install_backbone(args, config, source / 'saved')
    (source / 'model/bert').symlink_to(args.bert.resolve(), target_is_directory=True)
    suite = hydrate(json.loads((bundle / 'SUITE.json').read_text()), bundle, args)
    suite['test_methods'] = [args.method]
    suite['input_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in source.rglob('*') if p.is_file() and 'bert' not in p.parts}
    suite['data_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (source / 'dataset').rglob('*') if p.is_file()}
    (bundle / 'SUITE.json').write_text(json.dumps(suite, indent=2) + '\n')
    sys.path.insert(0, str(ROOT / 'code'))
    from compat import configure
    configure()
    os.chdir(source)
    sys.path[:0] = [str(source), str(bundle)]
    model = generator(args)
    if args.dataset == 'L' and args.method == 'RPP+':
        # Reuse the archived sentence-only refinement artifact, without test labels or scores.
        import refine_actions
        entries = [json.loads(line) for line in
                   (ROOT / 'logs/L-RPPplus/refinement-trace.jsonl').read_text().splitlines()]
        original_init = refine_actions.Refiner.__init__
        def cached_init(self, *a, **kw):
            original_init(self, *a, **kw)
            self.cache.update({entry['original_sentence']: entry for entry in entries})
        refine_actions.Refiner.__init__ = cached_init
    spec = importlib.util.spec_from_file_location('archived_runtime', bundle / 'run_source_train_eval.py')
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.train_and_evaluate(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['M', 'G', 'L'], required=True)
    parser.add_argument('--method', choices=['RPP', 'RPP+'], required=True)
    parser.add_argument('--llama', type=Path, required=True, help='Native Meta checkpoint directory')
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--bert', type=Path)
    parser.add_argument('--backbone', type=Path, help='Separately trained compatible backbone .pth; required for RPP/RPP+')
    parser.add_argument('--output', type=Path, required=True, help='A new output directory')
    args = parser.parse_args()
    if os.environ.get('RPP_REMOTE_GPU_JOB') != '1':
        parser.error('Run on a GPU worker with RPP_REMOTE_GPU_JOB=1')
    if not args.llama.is_dir() or not args.tokenizer.is_file():
        parser.error('Frozen LLaMA checkpoint/tokenizer is missing')
    config = json.loads((ROOT / 'config.json').read_text())
    if not any(r['dataset'] == args.dataset and r['method'] == args.method for r in config['runs']):
        parser.error('No measured archive exists for that dataset/method')
    try:
        actors(args, config)
    finally:
        if 'torch' in sys.modules:
            import torch
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
