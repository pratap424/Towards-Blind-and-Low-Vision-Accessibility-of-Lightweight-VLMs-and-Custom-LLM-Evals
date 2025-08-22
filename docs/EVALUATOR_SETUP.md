# Setting up the Local Evaluator for Custom Metrics

Our custom accessibility frameworks use an LLM locally to score descriptions. We used an open model via Ollama (`gpt-oss:20b`) to avoid network dependencies.

## Install Ollama (example)
- Download and install from `https://ollama.com`.
- Start server:
```bash
ollama serve
```
- Pull model:
```bash
ollama pull gpt-oss:20b
```

## Configure scripts
- Edit `configs/model_config.yaml` or the evaluator scripts to point to your Ollama URL, typically `http://localhost:11434`.

## Verify
Run a tiny evaluation:
```bash
python src/evaluation/cmc_ACaps_WAD.py \
  --ground_truth data/ground_truth/AvCaps_Qwen.json \
  --model_generated data/results/combined.json \
  --output data/results/smoke_avcaps_custom.json \
  --limit 3
```
You should see a small JSON with per-dimension scores. Increase limits for full runs. 