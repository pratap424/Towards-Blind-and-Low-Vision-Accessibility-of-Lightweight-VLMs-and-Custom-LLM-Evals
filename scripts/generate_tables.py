#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

# This script assumes evaluation JSONs are structured consistently,
# e.g., for standard NLP metrics:
# {
#   "metrics": {
#     "bleu_1": 0.X, "bleu_4": 0.Y, "meteor": 0.Z, "rouge_l": 0.A, "cider": 0.B, "spice": 0.C
#   }
# }
# For custom metrics:
# {
#   "statistics": {
#     "framework1_average_scores": {
#       "Spatial_Orientation": X, "Social_Interaction": Y, "Action_Event": Z, "Aesthetic_Atmospheric": A, "Overall_Score": O1
#     },
#     "framework2_average_scores": {
#       "Descriptiveness": X, "Objectivity": Y, "Accuracy": Z, "Clarity": A, "Overall_Score": O2
#     }
#   }
# }


def load_json_results(filepath: Path) -> Dict[str, Any]:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_nlp_table(data: Dict[str, Dict[str, float]]) -> str:
    header = "| Strategy / Dataset | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |\n"
    separator = "|--------------------|--------|--------|--------|---------|-------|-------|\n"
    rows = []
    for key, metrics in data.items():
        row = (
            f"| {key} | {metrics.get('bleu_1', 0.0):.4f} | {metrics.get('bleu_4', 0.0):.4f} | "
            f"{metrics.get('meteor', 0.0):.4f} | {metrics.get('rouge_l', 0.0):.4f} | "
            f"{metrics.get('cider', 0.0):.4f} | {metrics.get('spice', 0.0):.4f} |"
        )
        rows.append(row)
    return header + separator + "\n".join(rows) + "\n"

def format_custom_table(data: Dict[str, Dict[str, float]], framework_type: str) -> str:
    # framework_type: "multicontext" or "navigational"
    if framework_type == "multicontext":
        header = "| Strategy / Dataset | Spatial Orientation | Social Interaction | Action & Event | Aesthetic/Atmospheric |\n"
        separator = "|--------------------|---------------------|--------------------|----------------|-----------------------|\n"
        metrics_keys = ["Spatial_Orientation", "Social_Interaction", "Action_Event", "Aesthetic_Atmospheric"]
    elif framework_type == "navigational":
        header = "| Strategy / Dataset | Descriptiveness | Objectivity | Accuracy | Clarity |\n"
        separator = "|--------------------|-----------------|-------------|----------|---------|\n"
        metrics_keys = ["Descriptiveness", "Objectivity", "Accuracy", "Clarity"]
    else:
        raise ValueError("Invalid framework_type. Must be 'multicontext' or 'navigational'.")

    rows = []
    for key, scores in data.items():
        row_values = [f"{scores.get(mk, 0.0):.3f}" for mk in metrics_keys]
        row = f"| {key} | " + " | ".join(row_values) + " |"
        rows.append(row)
    return header + separator + "\n".join(rows) + "\n"

def format_summary_custom_table(data: Dict[str, Dict[str, float]]) -> str:
    # This table summarizes the 'overall scores' for both custom frameworks
    header = "| Strategy / Dataset | Multi-Context BLV (Overall) | Navigational Assistance (Overall) |\n"
    separator = "|--------------------|-----------------------------|-----------------------------------|\n"
    rows = []
    for key, scores in data.items():
        row = (
            f"| {key} | {scores.get('multicontext_overall', 0.0):.3f} | "
            f"{scores.get('navigational_overall', 0.0):.3f} |"
        )
        rows.append(row)
    return header + separator + "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate markdown tables from evaluation JSONs.")
    parser.add_argument("--manifest", required=True, type=Path,
                        help="Path to a JSON manifest file listing all evaluation results to aggregate.")
    parser.add_argument("--output_dir", default="data/results/tables", type=Path,
                        help="Directory to save the generated markdown tables.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    all_nlp_results: Dict[str, Dict[str, float]] = {}
    all_custom_multicontext_results: Dict[str, Dict[str, float]] = {}
    all_custom_navigational_results: Dict[str, Dict[str, float]] = {}
    all_custom_summary_results: Dict[str, Dict[str, float]] = {}

    for entry in manifest.get("evaluation_results", []):
        name = entry["name"] # e.g., "Charades - Combined (2.2B)"
        filepath = Path(entry["file"])
        result_type = entry["type"] # e.g., "nlp" or "custom"

        if not filepath.exists():
            print(f"Warning: Result file not found: {filepath}. Skipping.")
            continue

        results = load_json_results(filepath)

        if result_type == "nlp":
            if "metrics" in results:
                all_nlp_results[name] = results["metrics"]
            else:
                print(f"Warning: NLP results for {name} missing 'metrics' key.")
        elif result_type == "custom":
            if "statistics" in results:
                stats = results["statistics"]
                if "framework1_average_scores" in stats: # Multi-Context BLV
                    all_custom_multicontext_results[name] = {k: v for k, v in stats["framework1_average_scores"].items() if k != "Overall_Score"}
                    all_custom_summary_results.setdefault(name, {})["multicontext_overall"] = stats["framework1_average_scores"].get("Overall_Score", 0.0)
                if "framework2_average_scores" in stats: # Navigational Assistance
                    all_custom_navigational_results[name] = {k: v for k, v in stats["framework2_average_scores"].items() if k != "Overall_Score"}
                    all_custom_summary_results.setdefault(name, {})["navigational_overall"] = stats["framework2_average_scores"].get("Overall_Score", 0.0)
            else:
                print(f"Warning: Custom results for {name} missing 'statistics' key.")
        else:
            print(f"Warning: Unknown result type '{result_type}' for {name}.")

    # Generate Tables
    if all_nlp_results:
        with open(args.output_dir / "table_nlp.md", "w", encoding="utf-8") as f:
            f.write("## Table 1-2: Standard NLP Metrics Performance\n")
            f.write(format_nlp_table(all_nlp_results))
        print(f"Generated NLP table to {args.output_dir / 'table_nlp.md'}")

    if all_custom_multicontext_results:
        with open(args.output_dir / "table_custom_multicontext.md", "w", encoding="utf-8") as f:
            f.write("## Table 3-4, 6: Custom Metrics - Multi-Context BLV Framework\n")
            f.write(format_custom_table(all_custom_multicontext_results, "multicontext"))
        print(f"Generated Multi-Context table to {args.output_dir / 'table_custom_multicontext.md'}")

    if all_custom_navigational_results:
        with open(args.output_dir / "table_custom_navigational.md", "w", encoding="utf-8") as f:
            f.write("## Table 3-4, 7: Custom Metrics - Navigational Assistance Framework\n")
            f.write(format_custom_table(all_custom_navigational_results, "navigational"))
        print(f"Generated Navigational table to {args.output_dir / 'table_custom_navigational.md'}")

    if all_custom_summary_results:
        with open(args.output_dir / "table_custom_summary.md", "w", encoding="utf-8") as f:
            f.write("## Table 4: Custom Metrics - Overall Summary\n")
            f.write(format_summary_custom_table(all_custom_summary_results))
        print(f"Generated Custom Summary table to {args.output_dir / 'table_custom_summary.md'}")

    print("Table generation complete. Review .md files in 'data/results/tables/'")


if __name__ == "__main__":
    main() 