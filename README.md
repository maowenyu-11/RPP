# RPP and RPP+ reproduction

This repository covers the reproduction of RPP and RPP+.

## What is included

- `code/common` stores shared source and configuration contents;
  `code/variants` stores the remaining experiment-specific contents.
  `config.json` maps each experiment filename to its stored content.
- `dataset` contains the archived rerun data, with filename aliases in
  `config.json`.
- `saved` contains 12 actor and three rank-state checkpoints, plus the three
  pretrained recommender backbone checkpoints
  (`saved/pretrained-Games.pth`, `saved/pretrained-lastfm.pth` and
  `saved/pretrained-ml-1m.pth` for G, L and M respectively). The backbones can be
  passed with `--backbone`. BERT, LLaMA checkpoint and tokenizer weights are
  supplied separately.
- `logs` contains the recorded test and training rounds for RPP and RPP+.
- `MANIFEST.json` records SHA-256 and size for the released files.
- `reproduce.py` recomputes the six metrics from the recorded test logs.
- `run.py` runs inference with separately supplied models.

Meta's inference source retains its copyright notice and `LICENSE-LLAMA2.txt`.
Repository: https://github.com/maowenyu-11/RPP_
Paper: https://arxiv.org/abs/2407.17115

## Inspect and recompute

From the extracted package root, Python's standard library is sufficient:

```sh
python reproduce.py --check-files
python reproduce.py --dataset L --method RPP
```

The six metrics are computed from each recorded user's target and evaluator
top-10 ranking. Expected scores are not embedded in the program.

## Run inference with separately supplied models

Use a single CUDA GPU, a compatible CUDA-enabled PyTorch installation, and the
dependencies in `requirements.txt`. Supply native Meta LLaMA-2-7B-chat
weights/tokenizer and a compatible BERT snapshot; the retained
`saved/pretrained-*.pth` checkpoints, or a compatible separately trained
recommender backbone, can be passed with `--backbone`:

```sh
RPP_REMOTE_GPU_JOB=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python run.py --dataset L --method RPP --llama MODEL_DIR --tokenizer TOKENIZER_FILE --bert BERT_DIR --backbone saved/pretrained-lastfm.pth --output NEW_OUTPUT_DIR
RPP_REMOTE_GPU_JOB=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python run.py --dataset L --method RPP+ --llama MODEL_DIR --tokenizer TOKENIZER_FILE --bert BERT_DIR --backbone saved/pretrained-lastfm.pth --output NEW_OUTPUT_DIR
```

M/G are also accepted where corresponding records exist. Actor/rank-state
checkpoints are loaded, not retrained. RPP+ uses the documented reconstruction;
L also reuses the archived sentence-refinement cache. A newly trained backbone
changes the embeddings consumed by the supplied actors.
