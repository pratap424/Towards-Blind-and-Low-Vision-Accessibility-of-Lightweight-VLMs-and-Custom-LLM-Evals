# Reproducing the Paper Results (MMLoSo 2025, ACL Workshop)

This document maps each figure/table in the paper to precise commands in this repository. Paths assume you run from the repository root (`waste/`).

## 0) Environment and evaluator
- Install deps:
```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
- For custom accessibility metrics, start a local LLM evaluator (e.g., Ollama + `gpt-oss:20b`). See `docs/EVALUATOR_SETUP.md`.

## 1) Data preparation and keyframes
- Prepare CSV listing your dataset videos and (optionally) human annotations.
- Extract keyframes if needed (used in mobile/edge experiments):
```bash
python scripts/extract_keyframes.py --video /path/to/video.mp4 --output data/results/frames/video_0001 --max_frames 5
```

## 2) Figure 2 (Prompting strategies)
Generate descriptions using each strategy on a small subset to replicate the qualitative example:
```bash
# GPT4V (basic)
python src/models/smolonlyPrompt.py --csv_file data/video_list.csv --video_folder /path/to/videos --output data/results/gpt4v.json
# GPT4VAD (AD guidelines)
python src/models/prompt_AD.py --csv_file data/video_list.csv --video_folder /path/to/videos --output data/results/gpt4vad.json
# GPT4VHA (human annotations)
python src/models/prompt_HA.py --csv_file data/video_list.csv --video_folder /path/to/videos --human_annotations data/annotations/FINAL_annotations.csv --output data/results/gpt4vha.json
# Combined (HA+AD)
python src/models/prompt_HA_AD.py --videos_dir /path/to/videos --annotations_csv data/annotations/FINAL_annotations.csv --output_file data/results/combined.json
```

## 3) Tables 1–2 (Standard NLP metrics)
Run standard metrics on each output against the dataset ground truth.
```bash
# Charades (indoor)
python src/evaluation/video_description_generator.py --ground_truth data/ground_truth/Charades_Qwen.json --model_generated data/results/combined.json --output data/results/charades_nlp.json
# AVCaps (outdoor)
python src/evaluation/video_description_generator.py --ground_truth data/ground_truth/AvCaps_Qwen.json --model_generated data/results/combined.json --output data/results/avcaps_nlp.json
```
To build the tables from multiple strategy runs, use `scripts/generate_tables.py` (see Section 7).

## 4) Tables 3–4, 6–7 (Custom accessibility metrics)
- AVCaps (outdoor):
```bash
python src/evaluation/cmc_ACaps_WAD.py --ground_truth data/ground_truth/AvCaps_Qwen.json --model_generated data/results/combined.json --output data/results/avcaps_custom.json
```
- Charades (indoor):
```bash
python src/evaluation/cmc_charades_Csv.py --ground_truth data/ground_truth/Charades_Qwen.json --model_generated data/results/combined.json --output data/results/charades_custom.json
```
The outputs include per-dimension scores (Descriptiveness, Objectivity, Accuracy, Clarity) and Multi-Context dimensions (Spatial, Social, Action, Aesthetic). Aggregate across strategies/models using `scripts/generate_tables.py`.

## 5) Section 3.3 & 3.5 (Mobile/edge deployment; keyframes)
- Use the 500M variant with FP32/INT8 as needed within the model scripts. For edge runs, ensure CPU mode and use keyframe extraction to minimize compute.

## 6) Table 5 (Latency, Peak RAM, Approx Model Size)
```bash
# 500M FP32 CPU
python scripts/measure_performance.py --model HuggingFaceTB/SmolVLM2-500M-Video-Instruct --precision fp32 --device cpu --runs 5 --output data/results/perf_500m_fp32_cpu.json
# 2.2B INT8 CPU
python scripts/measure_performance.py --model HuggingFaceTB/SmolVLM2-2.2B-Video-Instruct --precision int8 --device cpu --runs 5 --output data/results/perf_2p2b_int8_cpu.json
```

## 7) Build tables automatically
Provide a manifest of outputs per strategy/model/dataset to the table builder:
```bash
python scripts/generate_tables.py \
  --manifests configs/table_manifests/example.json \
  --out_md data/results/tables.md
```
The script composes markdown tables matching formatting of Tables 1–4, 6–7 from the evaluation JSONs.

## 8) Randomness and seeds
- Generation in these scripts is largely deterministic at low temperature (0.01). If you further constrain randomness, set seeds via `torch.manual_seed(SEED)` in the model loaders.

## 9) Notes
- Full dataset-scale runs will take time. Start with a small CSV subset to validate the pipeline.
- Use `--max_frames 3` for faster local testing; we used 3–5 in the paper depending on the scenario. 