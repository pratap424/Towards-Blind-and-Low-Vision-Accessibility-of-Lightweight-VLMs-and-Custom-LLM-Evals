# Usage Guide

This guide provides detailed commands to reproduce the paper’s pipelines.

## 1) Setup
```bash
ython -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Generate descriptions
- GPT4V (basic prompt):
```bash
python src/models/smolonlyPrompt.py \
  --csv_file data/video_list.csv \
  --video_folder /path/to/videos \
  --output data/results/gpt4v_results.json
```
- GPT4VAD (AD guidelines):
```bash
python src/models/prompt_AD.py \
  --csv_file data/video_list.csv \
  --video_folder /path/to/videos \
  --output data/results/gpt4vad_results.json \
  --max_frames 5
```
- GPT4VHA (human annotations):
```bash
python src/models/prompt_HA.py \
  --csv_file data/video_list.csv \
  --video_folder /path/to/videos \
  --human_annotations data/annotations/FINAL_annotations.csv \
  --output data/results/gpt4vha_results.json
```
- Combined (HA + AD):
```bash
python src/models/prompt_HA_AD.py \
  --videos_dir /path/to/videos \
  --annotations_csv data/annotations/FINAL_annotations.csv \
  --output_file data/results/combined_results.json
```

CSV formats:
```csv
video_name
clip_0001.mp4
```
```csv
vedio_id,descriptions
clip_0001,"desc 1; desc 2"
```

## 3) Evaluate
- Standard NLP metrics:
```bash
python src/evaluation/video_description_generator.py \
  --ground_truth data/ground_truth/AvCaps_Qwen.json \
  --model_generated data/results/combined_results.json \
  --output data/results/avcaps_nlp_eval.json
```
- Custom accessibility (AVCaps):
```bash
python src/evaluation/cmc_ACaps_WAD.py \
  --ground_truth data/ground_truth/AvCaps_Qwen.json \
  --model_generated data/results/combined_results.json \
  --output data/results/avcaps_accessibility_eval.json
```
- Custom accessibility (Charades):
```bash
python src/evaluation/cmc_charades_Csv.py \
  --ground_truth data/ground_truth/Charades_Qwen.json \
  --model_generated data/results/combined_results.json \
  --output data/results/charades_accessibility_eval.json
```

## 4) Configuration
Edit `configs/model_config.yaml` to switch between SmolVLM2-500M and 2.2B, max tokens, temperature, and evaluator server URL (for local LLM-based custom metrics).

## 5) Tips
- Use 500M for CPU/mobile and 2.2B for best accuracy.
- Reduce `max_frames` to speed up processing.
- Ensure FFmpeg is installed if you hit codec issues.