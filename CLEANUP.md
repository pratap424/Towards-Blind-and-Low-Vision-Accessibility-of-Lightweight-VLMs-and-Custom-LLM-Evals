# Cleanup and File Provenance

This document lists what to keep for the public repo (used in the paper) and what to remove or archive. Keeping the repo lean helps reviewers navigate quickly.

## Keep (paper-used code)
- `src/models/`
  - `prompt_AD.py`
  - `prompt_HA.py`
  - `prompt_HA_AD.py`
  - `smolonlyPrompt.py`
  - `smolvlmPAD_backup.py` (retain until `utils/smolvlmPAD.py` fully covers parity)
- `src/evaluation/`
  - `video_description_generator.py`
  - `custommetric_csv.py`
  - `cmc_ACaps_WAD.py`
  - `cmc_charades_Csv.py`
  - `cmc_chardes_wad.py`
- `src/analysis/`
  - `coco_metrics.py`
  - `inference_video.py`
- `src/utils/smolvlmPAD.py`
- `configs/model_config.yaml`
- `data/ground_truth/AvCaps_Qwen.json`
- `data/ground_truth/Charades_Qwen.json`
- `docs/USAGE.md`, `REPOSITORY_STRUCTURE.md`, `README.md`
- `scripts/setup.sh`, `scripts/run_evaluation.sh`
- `requirements.txt`

## Archive (results and large artifacts)
- `data/results/` JSON files generated during experiments
- Large CSVs under the repo root that summarize latency/quant results
- PDF and TeX files for the paper manuscript

Move these to a `releases/` or `artifacts/` area (e.g., GitHub Release assets) rather than versioning large files in Git.

## Remove (legacy/duplicates, not required for reproduction)
Root-level files that duplicate functionality or are unrelated to the final pipelines:
- `prompt_AD.py`, `prompt_HA.py`, `prompt_HA_AD.py`, `smolonlyPrompt.py` at repo root (use `src/models/` versions)
- `smolvlmPAD.py` at repo root (use `src/utils/smolvlmPAD.py`)
- `smol inference/` directory (redundant with `src/analysis/inference_video.py`)
- `customMetric.py`, `customMetirc_2.2B.py` at repo root (use `src/evaluation/` pipelines)
- `cmc_chardes_wad.py` at repo root (use `src/evaluation/cmc_chardes_wad.py`)
- `video_description_generator.py` at repo root (use `src/evaluation/video_description_generator.py`)
- Temporary notebooks/scripts: `Untitled13.ipynb`, `untitled13.py`
- Unused installers/binaries/media under `unused/`
- Image/video samples not required for testing

## Notes
- Before deleting, verify that any referenced paths in scripts align with the `src/` locations.
- If any root-level file contains improvements not ported to `src/`, merge those changes into the `src/` counterpart before removal.
- Keep small example inputs/outputs for quick verification, but avoid large datasets in Git. 