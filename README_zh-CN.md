# MLC-SLM Track 2

[English](README.md) | [简体中文](README_zh-CN.md)

比赛地址:
https://www.codabench.org/competitions/17172/#/results-tab
最终得分：0.85，主办方回复论文没按他的要求，也不去复现我的代码，现将代码开源。

本目录包含 MLC-SLM Track 2 的训练题生成、本地多模态推理、结果融合和开发集评测代码。核心模型为 Qwen3-Omni，推理通过本地 vLLM 完成。

仓库只提交代码和无隐私的格式示例，不包含比赛数据、音频、评测问题、Task 1 预测、模型权重、API 密钥及运行产物。真实输入建议放在 `data/` 下，该目录默认被 Git 忽略。

## 方案概述

Track 2 是基于长音频的单项选择题。问题可能同时考察对话内容、说话人、情绪、语气、停顿，以及指定时间段内的声学现象。仅把完整长音频交给模型，模型需要同时完成定位、说话人辨别和问答，推理成本较高，也容易遗漏局部信息。

本方案复用 Track 1 的分段和转写结果，为每段音频提供：

- 起止时间；
- 说话人标签；
- 自动语音识别文本。

这些信息作为导航上下文加入提示词，帮助模型先定位相关片段，再结合原始音频回答问题。最终答案要求输出为 `\boxed{A}`、`\boxed{B}` 等形式，代码会从模型响应中提取选项。

整体流程如下：

```mermaid
flowchart LR
    Q["Task 2 问题与选项"] --> M["按 session_id 对齐"]
    W["wav.scp 与原始音频"] --> M
    T["Task 1 时间戳、说话人、转写"] --> M
    M --> S{"音频输入策略"}
    S --> F["完整音频"]
    S --> G["按 Task 1 分段"]
    S --> H["按问题时间戳截取"]
    F --> V["Qwen3-Omni + vLLM 多次生成"]
    G --> V
    H --> V
    V --> P["单次运行内多数投票"]
    P --> E["跨策略加权融合（可选）"]
    E --> O["hyp.txt 与 submission.zip"]
```

## 三种推理策略

| 策略 | 脚本 | 音频输入 | 特点 |
| --- | --- | --- | --- |
| 完整音频基线 | `infer_task2_qwen3_vllm.py` | 每道题输入一条完整音频 | 信息最完整，适合作为稳定基线；长音频计算量较大 |
| Task 1 分段音频 | `infer_task2_qwen3_vllm_segmented_audio.py` | 按 Task 1 片段裁剪并逐段输入 | 音频与说话人/转写对齐更直接；多模态输入数量可能很多 |
| 时间戳选段 | `infer_task2_qwen3_vllm_timestamp_audio.py` | 从题目解析时间范围，只输入相关片段 | 更聚焦且节省计算；依赖题目中的时间戳，需设置无时间戳时的回退策略 |

三个脚本使用相同的问题、音频映射和 Task 1 预测格式，并输出相同的提交文件，因此可以分别运行后再融合。

默认情况下，每道题生成 5 次，温度依次为 `0.0,0.05,0.1,0.15,0.2`，然后进行多数投票。使用 `--send-seed` 可以给每次生成设置可复现的种子。不同策略的结果还能由 `fuse_task2_predictions.py` 再做一次加权投票。

## 目录结构

```text
track2/
├── data/                  本地数据，Git 默认忽略
├── examples/              不含真实比赛数据的格式示例
├── runs/                  推理和评测输出，Git 默认忽略
├── src/
│   ├── task2_inference_common.py
│   ├── infer_task2_qwen3_vllm.py
│   ├── infer_task2_qwen3_vllm_segmented_audio.py
│   ├── infer_task2_qwen3_vllm_timestamp_audio.py
│   ├── fuse_task2_predictions.py
│   ├── score_task2_dev.py
│   ├── generate_task2_questions_gemini.py
│   └── rewrite_audio_paths.py
├── tests/
├── requirements.txt
└── requirements-generation.txt
```

## 代码说明

### `task2_inference_common.py`

三个推理策略共用的轻量运行层，集中管理命令行参数、单声道音频读取、vLLM 初始化、批量生成、失败重试、多数投票以及提交文件写入。策略脚本不再各自复制这些流程，修改公共推理行为时只需要改这一处。

### `infer_task2_qwen3_vllm.py`

完整音频基线，也是三种策略共用的数据和提示词定义所在，主要负责：

- 读取并校验问题 JSONL；
- 解析 `wav.scp`，根据路径和录音 ID 建立会话映射；
- 读取 Task 1 的分段、说话人和转写结果；
- 构造 Qwen3-Omni 多模态对话模板；
- 将完整录音作为单个音频输入交给模型。

该脚本还提供 `--print-model-inputs` 和 `--dump-model-inputs`，可以在加载模型前检查最终提示词、音频映射和 Task 1 上下文。

### `infer_task2_qwen3_vllm_segmented_audio.py`

只实现分段策略：根据 Task 1 时间边界在内存中裁剪音频，每个片段与其绝对时间、说话人标签和转写文本交错输入模型。`--max-audio-segments` 用于限制每道题的音频片段数；只有明确接受截断时才应配合 `--truncate-audio-segments`。

### `infer_task2_qwen3_vllm_timestamp_audio.py`

只实现时间戳策略：从问题文本中解析单个时间点或时间范围，并对范围增加左右 padding 后裁剪音频。主要参数包括：

- `--pad-left`、`--pad-right`：时间范围左右扩展秒数；
- `--single-timestamp-window-sec`：问题只出现一个时间点时的窗口长度；
- `--no-timestamp-audio`：问题没有时间戳时使用 `none`、`first` 或 `full` 回退；
- `--max-audio-chunks`：限制每道题的音频块数量。

### `fuse_task2_predictions.py`

读取多个 `predictions.jsonl`，优先使用每个文件中保存的 `vote_counts` 或逐次 `votes`，按 `--weights` 累加各选项得分。它既支持完整运行，也支持只覆盖部分题目的专项运行。融合后会重新生成标准提交文件。

### `score_task2_dev.py`

包含两个子命令：

- `prepare`：把按会话嵌套的开发集标注展开成推理所需的 `questions_options.jsonl` 和 `wav.scp`；
- `score`：评测 `hyp.txt`、`submission.zip` 或 `predictions.jsonl`，统计正确、错误、缺失、非法和额外预测，并可按语言汇总。

### `generate_task2_questions_gemini.py`

可选的训练题构造工具。它根据训练集音频/转写生成带答案、类别、难度、证据和参考时间段的选择题，同时输出适合监督微调的数据。该工具会调用商业 API，只应用于规则允许的训练数据构造，不能用于评测集推理。使用前请再次核对比赛规则。

### `rewrite_audio_paths.py`

用于批量替换 JSONL 顶层路径字段的前缀。它禁止输入和输出使用同一个文件，默认也不会覆盖已有输出，避免路径修正时破坏原始标注。

## 环境安装

推理面向 Linux 和 NVIDIA GPU 环境。先安装与机器 CUDA 环境匹配的 PyTorch，再安装本目录依赖：

```bash
cd track2
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

默认模型为 `Qwen/Qwen3-Omni-30B-A3B-Instruct`，也可以通过 `--model` 指定本地模型目录。代码为了兼容 Qwen3-Omni，默认在进程内设置 `VLLM_USE_V1=0`；如果运行环境已经支持其他配置，可以在启动前自行覆盖。

## 输入格式

主推理流程需要三个文件。完整的合成示例位于 [`examples/`](examples/README.md)。

### 问题文件

`questions_options.jsonl` 每行对应一道题：

```json
{"session_id":"demo_session","question_id":"Q001","question_stem":"Which speaker greets the other speaker?","options":[{"label":"A","text":"Speaker 1"},{"label":"B","text":"Speaker 2"}]}
```

### 音频映射

`wav.scp` 每行保存会话 ID 和音频路径：

```text
demo_session /data/audio/demo.wav
```

### Task 1 预测

`task1_predictions.jsonl` 至少需要会话标识、音频信息和分段结果：

```json
{"session_id":"demo_session","wav":"/data/audio/demo.wav","audio_duration":4.0,"segments":[{"start":0.0,"end":1.5,"speaker":0,"text":"Hello, welcome."},{"start":1.8,"end":3.5,"speaker":1,"text":"Thank you."}]}
```

三个文件中的 `session_id` 必须能对应起来。正式推理前建议先预览模型输入，以便尽早发现录音 ID、路径或 Task 1 结果不匹配的问题。

## 快速运行

### 1. 检查模型输入

此命令不会加载 vLLM 模型：

```bash
python src/infer_task2_qwen3_vllm.py \
  --questions data/questions_options.jsonl \
  --wav-scp data/eval_wav.scp \
  --task1-predictions data/task1_predictions.jsonl \
  --out-dir runs/preview \
  --print-model-inputs 2
```

如需保存全部输入，使用：

```bash
--dump-model-inputs runs/model_inputs.jsonl
```

### 2. 运行完整音频基线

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

每道题会展开为 `--num-votes` 个生成请求，因此实际生成批量约为 `batch-size × num-votes`。显存不足时优先降低 `--batch-size`，必要时再减少投票次数。

### 3. 运行分段音频策略

```bash
python src/infer_task2_qwen3_vllm_segmented_audio.py \
  --questions data/questions_options.jsonl \
  --wav-scp data/eval_wav.scp \
  --task1-predictions data/task1_predictions.jsonl \
  --out-dir runs/segmented \
  --model /path/to/model \
  --tensor-parallel-size 4 \
  --batch-size 2 \
  --send-seed \
  --resume
```

### 4. 运行时间戳选段策略

```bash
python src/infer_task2_qwen3_vllm_timestamp_audio.py \
  --questions data/questions_options.jsonl \
  --wav-scp data/eval_wav.scp \
  --task1-predictions data/task1_predictions.jsonl \
  --out-dir runs/timestamp \
  --model /path/to/model \
  --tensor-parallel-size 4 \
  --batch-size 4 \
  --pad-left 2 \
  --pad-right 2 \
  --send-seed \
  --resume
```

## 输出与提交

三种推理策略都会在 `--out-dir` 中生成：

- `predictions.jsonl`：调试记录，包含提示词、每次投票的 `response`、最终选项和错误信息；
- `hyp.txt`：每行格式为 `<session_id> <question_id> <A|B|C|D>`；
- `submission.zip`：只包含 `hyp.txt` 的 Codabench 提交包。

代码在生成失败时可以写入 `--fallback-answer`。因此提交前不能只检查 `hyp.txt`，还应检查 `predictions.jsonl` 中的 `error`、`votes` 和每次投票的 `response`，避免回退答案掩盖实际推理失败。

## 多策略融合

```bash
python src/fuse_task2_predictions.py \
  --predictions \
    runs/baseline/predictions.jsonl \
    runs/timestamp/predictions.jsonl \
    runs/segmented/predictions.jsonl \
  --questions data/questions_options.jsonl \
  --weights 1,1,1 \
  --out-dir runs/fused
```

`--questions` 用于固定输出题目和顺序。默认要求所有题目至少在一个来源中有有效预测；只有明确接受统一回退答案时才使用 `--allow-missing`。

## 开发集准备与评分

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

如果标注中的音频前缀与当前机器不一致，可以生成一个新文件：

```bash
python src/rewrite_audio_paths.py \
  --input data/dev_qa_gold.original.jsonl \
  --output data/dev_qa_gold.jsonl \
  --old-prefix mlc-slm-2nd-dev/ \
  --new-prefix /data/mlc-slm-2nd-dev/
```

## 可选：生成训练选择题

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

使用 `--no-include-audio` 可以只根据转写文本生成问题。输出包括带答案问题、监督微调记录、被拒绝问题和失败日志，便于后续清洗和审计。

## 复现与排错建议

1. 先用 `--print-model-inputs` 检查 `session_id`、音频路径、提示词和 Task 1 分段。
2. 使用 `--limit` 在少量题目上验证环境，再启动完整推理。
3. 固定 `--seed`、`--vote-seed-base`、`--vote-temperatures`，并启用 `--send-seed`。
4. 长任务使用 `--resume`；恢复时脚本会读取已有 `predictions.jsonl`。
5. 分段策略注意多模态输入数量，时间戳策略注意无时间戳问题的回退设置。
6. 提交前核对题目数量、顺序、非法答案、缺失答案和 `submission.zip` 内是否只有 `hyp.txt`。

## 轻量测试

以下检查不需要 GPU 或模型权重：

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```
