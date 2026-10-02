# Repository Structure and File Organization

This document summarizes where the code used in the MMLoSo 2025 (ACL Workshop) paper lives. All paper-relevant code is under `src/` and `utils/`.

## Directory tree (authoritative paths)
```
src/
  models/
    prompt_AD.py            # AD Guidelines only (GPT4VAD)
    prompt_HA.py            # Human Annotations only (GPT4VHA)
    prompt_HA_AD.py         # Combined (HA + AD)
    smolonlyPrompt.py       # Basic prompt (GPT4V)
    smolvlmPAD_backup.py    # Backup utilities
  evaluation/
    video_description_generator.py  # Standard NLP metrics
    custommetric_csv.py             # CSV helpers
    cmc_ACaps_WAD.py               # AVCaps (custom frameworks)
    cmc_charades_Csv.py            # Charades (custom frameworks)
    cmc_chardes_wad.py             # Additional Charades evaluation
  analysis/
    coco_metrics.py         # CIDEr/SPICE helpers
    inference_video.py      # Inference helper, latency profiling
src/utils/
  smolvlmPAD.py             # SmolVLM processing utilities
configs/
  model_config.yaml         # Example configuration (models/eval)
```

Data used in the paper:
```
data/
  ground_truth/
    AvCaps_Qwen.json
    Charades_Qwen.json
  annotations/              # user-provided
  results/                  # generated outputs
```

Scripts:
```
scripts/
  setup.sh
  run_evaluation.sh
```

For files that will be removed or archived before public release, see `CLEANUP.md`. This keeps the repository focused for reviewers and reproducible for the community.