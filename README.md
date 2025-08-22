# Towards Blind and Low-Vision Accessibility of Lightweight VLMs and Custom LLM-Evals

This repository hosts the code used for the ICVGIP 2025 submission (ID 364): "Towards Blind and Low-Vision Accessibility of Lightweight VLMs and Custom LLM-Evals". It contains the prompting pipelines for SmolVLM2 model variants, the dual accessibility evaluation frameworks, and scripts to reproduce the quantitative results reported in the paper.

## What this repo contains
- Four prompting strategies evaluated on SmolVLM2-500M-Video-Instruct and SmolVLM2-2.2B-Video-Instruct
- Two complementary accessibility evaluation frameworks:
  - Multi-Context BLV Framework: Spatial Orientation, Social Interaction, Action & Event, Aesthetic/Atmospheric
  - Navigation Assistance Framework: Descriptiveness, Objectivity, Accuracy, Clarity
- Implementations for standard NLP metrics (BLEU, METEOR, ROUGE-L, CIDEr, SPICE)
- Mobile/edge-friendly inference and keyframe extraction utilities

## Directory layout
```
src/
  models/                     # Prompting strategies (SmolVLM2-based)
    prompt_AD.py              # AD Guidelines only (GPT4VAD)
    prompt_HA.py              # Human Annotations only (GPT4VHA)
    prompt_HA_AD.py           # HA + AD Guidelines (Combined)
    smolonlyPrompt.py         # Basic prompt only (GPT4V)
    smolvlmPAD_backup.py      # Backup utilities for model processing
  evaluation/                 # Evaluation pipelines
    video_description_generator.py  # Standard NLP metrics
    custommetric_csv.py             # CSV helpers
    cmc_ACaps_WAD.py               # AVCaps pipeline (custom accessibility)
    cmc_charades_Csv.py            # Charades pipeline (custom accessibility)
    cmc_chardes_wad.py             # Additional Charades evaluation (WAD)
  analysis/
    coco_metrics.py           # CIDEr & SPICE via COCO tools
    inference_video.py        # Lightweight inference helper (2.2B/500M)
src/utils/
  smolvlmPAD.py               # Core SmolVLM processing utilities
configs/
  model_config.yaml           # Example configuration
  table_manifests/            # Manifests for table generation
data/
  ground_truth/               # Ground-truth JSONs used in paper
    AvCaps_Qwen.json
    Charades_Qwen.json
  annotations/                # Human annotations (user-provided)
  results/                    # Place for model/eval outputs
scripts/
  setup.sh, run_evaluation.sh # Convenience scripts
  extract_keyframes.py        # Video preprocessing utility
  measure_performance.py      # Latency/memory profiling
  generate_tables.py          # Automate table generation from results
requirements.txt
```

If you are browsing the repository for review: all code used in the paper resides under `src/` and `utils/`. Duplicates and legacy scripts at the repository root are scheduled for removal; see `CLEANUP.md`.

## Environment setup
```bash
python -m venv .venv
. .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Minimum tested versions: Python 3.8+, torch 1.9+, transformers 4.21+.

## Data preparation
- AVCaps (outdoor) and Charades (indoor) ground-truth files used in the paper are included under `data/ground_truth/` as `AvCaps_Qwen.json` and `Charades_Qwen.json`.
- Provide your own videos and (optional) human annotations CSV when running the HA/Combined pipelines.

Example CSV formats:
```csv
# videos list
video_name
clip_0001.mp4
clip_0002.mp4
```
```csv
# human annotations
vedio_id,descriptions
clip_0001,"desc 1; desc 2"
```

## Generating video descriptions (four prompting strategies)
- Basic Prompt (GPT4V):
```bash
python src/models/smolonlyPrompt.py \
  --csv_file data/video_list.csv \
  --video_folder /path/to/videos \
  --output data/results/gpt4v_results.json
```
- AD Guidelines only (GPT4VAD):
```bash
python src/models/prompt_AD.py \
  --csv_file data/video_list.csv \
  --video_folder /path/to/videos \
  --output data/results/gpt4vad_results.json
```
- Human Annotations only (GPT4VHA):
```bash
python src/models/prompt_HA.py \
  --csv_file data/video_list.csv \
  --video_folder /path/to/videos \
  --human_annotations data/annotations/FINAL_annotations.csv \
  --output data/results/gpt4vha_results.json
```
- Combined (HA + AD Guidelines):
```bash
python src/models/prompt_HA_AD.py \
  --videos_dir /path/to/videos \
  --annotations_csv data/annotations/FINAL_annotations.csv \
  --output_file data/results/combined_results.json
```

Notes
- Keyframe extraction and token limits are configured inside the scripts; defaults match the paper (max_frames 3–5, max_new_tokens ~1500, temperature ~0.01).
- Both SmolVLM2-500M and 2.2B variants are supported. Use the helper in `src/utils/smolvlmPAD.py` or `analysis/inference_video.py` depending on your environment.

## Evaluation
### Standard NLP metrics
```bash
python src/evaluation/video_description_generator.py \
  --ground_truth data/ground_truth/AvCaps_Qwen.json \
  --model_generated data/results/combined_results.json \
  --output data/results/avcaps_nlp_eval.json
```

### Custom accessibility frameworks
- AVCaps (outdoor) pipeline (Multi-Context + Navigation Assistance):
```bash
python src/evaluation/cmc_ACaps_WAD.py \
  --ground_truth data/ground_truth/AvCaps_Qwen.json \
  --model_generated data/results/combined_results.json \
  --output data/results/avcaps_accessibility_eval.json
```
- Charades (indoor) pipeline:
```bash
python src/evaluation/cmc_charades_Csv.py \
  --ground_truth data/ground_truth/Charades_Qwen.json \
  --model_generated data/results/combined_results.json \
  --output data/results/charades_accessibility_eval.json
```

The custom metrics are computed locally using an open LLM (e.g., `gpt-oss:20b` via Ollama) as described in the paper. If you plan to replicate the exact setup, start an Ollama server and pull the model, then configure the URL in `configs/model_config.yaml` or the evaluator script. See `docs/EVALUATOR_SETUP.md` for more details.

## Reproducing paper tables and figures
A comprehensive guide is available in `docs/REPRODUCE.md`, mapping each table and figure to specific commands. This includes:
- **Figure 2 (Prompting strategies)**: Running the individual model generation scripts.
- **Tables 1-2 (Standard NLP metrics)**: Running `src/evaluation/video_description_generator.py`.
- **Tables 3-4, 6-7 (Custom accessibility metrics)**: Running `src/evaluation/cmc_ACaps_WAD.py` and `src/evaluation/cmc_charades_Csv.py`.
- **Table 5 (Latency, memory, size)**: Using `scripts/measure_performance.py` with different model/precision/device settings.
- **Automated Table Generation**: Use `scripts/generate_tables.py` with a manifest file (e.g., `configs/table_manifests/example.json`) to create markdown tables from your aggregated results.

## Mobile/edge deployment (summary)
- Use the 500M variant for mobile/CPU-only settings.
- Convert videos to keyframes using FFmpeg with `scripts/extract_keyframes.py`.
- Termux + `llama.cpp`/Ollama-style local LLMs can be used to avoid network dependency for custom metric computation.

## Frequently asked questions
- Which files are authoritative? Everything under `src/` and `scripts/`.
- What are legacy/duplicates? Root-level scripts named similarly to those in `src/` are legacy and have been removed. See `CLEANUP.md` for the full deletion plan.

## Citation
If this code helps your research, please cite our ICVGIP 2025 submission (ID 364).

```
@inproceedings{icvgip2025_blv_smolvlm,
  title     = {Towards Blind and Low-Vision Accessibility of Lightweight VLMs and Custom LLM-Evals},
  booktitle = {ICVGIP},
  year      = {2025},\
  note      = {Submission ID 364}
}
```

## License
MIT License. See `LICENSE`.

## Acknowledgements
We thank the SmolVLM2 authors and the creators of the AVCaps and Charades datasets, and the accessibility community for guidance on AD best practices.

---
For a list of files removed or archived from the initial project state, see `CLEANUP.md`.