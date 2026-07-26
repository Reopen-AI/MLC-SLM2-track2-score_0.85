# MLC-SLM Track 2

[English](README.md) | [简体中文](README_zh-CN.md)

Utilities for Task 2 multiple-choice question generation, local Qwen3-Omni
inference with vLLM, prediction fusion, and development-set scoring.

The repository intentionally excludes released datasets, evaluation questions,
audio, Task 1 predictions, model weights, API credentials, and generated runs.
Place local inputs under `data/` or pass their paths explicitly.

## Layout

```text
track2/
├── data/                  Local data (ignored by Git)
├── examples/              Synthetic format examples
├── runs/                  Generated outputs (ignored by Git)
├── src/
│   ├── task2_inference_common.py
│   ├── infer_task2_qwen3_vllm.py
│   ├── infer_task2_qwen3_vllm_segmented_audio.py
│   ├── infer_task2_qwen3_vllm_timestamp_audio.py
│   ├── fuse_task2_predictions.py
│   ├── score_task2_dev.py
│   ├── generate_task2_questions_gemini.py
│   └── rewrite_audio_paths.py
├── requirements.txt
└── requirements-generation.txt
```

## Environment

Inference is designed for Linux with NVIDIA GPUs. Install a PyTorch/CUDA stack
compatible with your machine, then install the Task 2 dependencies:

```bash
cd track2
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The scripts default to `Qwen/Qwen3-Omni-30B-A3B-Instruct`. A local model path
can be supplied with `--model`. vLLM V1 is disabled by default inside the
inference clients for Qwen3-Omni compatibility; set `VLLM_USE_V1` yourself to
override that behavior.

## Inputs

The main inference path expects three files:

- `questions_options.jsonl`: one question per line with `session_id`,
  `question_id`, `question_stem`, and labeled `options`.
- `wav.scp`: `<session_id> <audio_path>` per line.
- `task1_predictions.jsonl`: timestamped Task 1 segments used as transcript and
  speaker context.

Synthetic schemas are available in [`examples/`](examples/). Real audio paths
may be absolute or relative to the working directory. Session IDs must match
across the three inputs.

## Baseline inference

The baseline sends the full recording as one audio input and adds the Task 1
timestamped transcript to the prompt:

```bash
python src/infer_task2_qwen3_vllm.py \
  --questions data/questions_options.jsonl \
  --wav-scp data/eval_wav.scp \
  --task1-predictions data/task1_predictions.jsonl \
  --out-dir runs/baseline \
  --model /path/to/Qwen3-Omni-30B-A3B-Instruct \
  --tensor-parallel-size 4 \
  --batch-size 4 \
  --send-seed \
  --resume
```

Each question expands to `--num-votes` generation requests. Reduce
`--batch-size` or `--num-votes` if GPU memory is tight.

To validate mappings and inspect prompts without loading the model:

```bash
python src/infer_task2_qwen3_vllm.py \
  --questions data/questions_options.jsonl \
  --wav-scp data/eval_wav.scp \
  --task1-predictions data/task1_predictions.jsonl \
  --out-dir runs/preview \
  --print-model-inputs 2
```

Use `--dump-model-inputs runs/model_inputs.jsonl` for a JSONL dump.

## Alternative audio strategies

Both variants accept the common baseline arguments and produce the same output
format.

### Task 1 segment audio

`infer_task2_qwen3_vllm_segmented_audio.py` crops one audio clip per Task 1
segment and interleaves it with the segment timestamp, speaker, and transcript.
This can create many multimodal inputs; use `--max-audio-segments` when needed.

```bash
python src/infer_task2_qwen3_vllm_segmented_audio.py \
  --questions data/questions_options.jsonl \
  --wav-scp data/eval_wav.scp \
  --task1-predictions data/task1_predictions.jsonl \
  --out-dir runs/segmented \
  --model /path/to/model \
  --tensor-parallel-size 4 \
  --batch-size 2 \
  --send-seed --resume
```

### Timestamp-selected audio

`infer_task2_qwen3_vllm_timestamp_audio.py` extracts timestamp ranges from each
question and sends only the corresponding clips. Questions without timestamps
default to no audio; set `--no-timestamp-audio first` or `full` to change the
fallback.

```bash
python src/infer_task2_qwen3_vllm_timestamp_audio.py \
  --questions data/questions_options.jsonl \
  --wav-scp data/eval_wav.scp \
  --task1-predictions data/task1_predictions.jsonl \
  --out-dir runs/timestamp \
  --model /path/to/model \
  --tensor-parallel-size 4 \
  --batch-size 4 \
  --pad-left 2 --pad-right 2 \
  --send-seed --resume
```

## Outputs and submission

Every inference strategy writes:

- `predictions.jsonl`: debug records, raw generations, and vote details.
- `hyp.txt`: one `<session_id> <question_id> <A|B|C|D>` record per line.
- `submission.zip`: Codabench archive containing only `hyp.txt`.

Review `hyp.txt` before uploading. A fallback answer can hide failed model
generations, so also inspect the `error` and `votes` fields in
`predictions.jsonl`.

## Fuse runs

Combine complete or partial prediction files with optional source weights:

```bash
python src/fuse_task2_predictions.py \
  --predictions runs/baseline/predictions.jsonl runs/timestamp/predictions.jsonl \
  --questions data/questions_options.jsonl \
  --weights 1,1 \
  --out-dir runs/fused
```

## Prepare and score the development set

The public development QA file is nested by session. Flatten it into inference
inputs, then score `hyp.txt`, `submission.zip`, or `predictions.jsonl`:

```bash
python src/score_task2_dev.py prepare \
  --gold data/dev_qa_gold.jsonl \
  --out-dir runs/dev

python src/score_task2_dev.py score \
  --gold data/dev_qa_gold.jsonl \
  --predictions runs/baseline/submission.zip \
  --by-language \
  --errors-jsonl runs/baseline/errors.jsonl
```

If released metadata contains obsolete audio prefixes, use the non-destructive
path utility. It requires a separate output file:

```bash
python src/rewrite_audio_paths.py \
  --input data/dev_qa_gold.original.jsonl \
  --output data/dev_qa_gold.jsonl \
  --old-prefix mlc-slm-2nd-dev/ \
  --new-prefix /data/mlc-slm-2nd-dev/
```

## Optional training-QA generation

Commercial APIs are used only to construct training questions, never for
evaluation inference. Check the current competition rules before use.

```bash
python -m pip install -r requirements-generation.txt
export GEMINI_API_KEY=...

python src/generate_task2_questions_gemini.py \
  --input /path/to/train_json_or_dir \
  --audio-root /path/to/audio_root \
  --out-dir runs/generated_qa \
  --questions-per-session 12 \
  --include-audio \
  --resume
```

Use `--no-include-audio` for transcript-only generation. The output directory
contains accepted questions, SFT records, rejected questions, and failures.

## Lightweight checks

Checks that do not require a GPU or model weights:

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```
