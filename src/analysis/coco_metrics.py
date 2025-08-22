# -*- coding: utf-8 -*-
"""
COCO Evaluation Metrics for Video Description
Calculates CIDEr and SPICE metrics using pycocoevalcap

This script was originally developed in Google Colab for calculating
standard NLP metrics (BLEU, METEOR, ROUGE-L, CIDEr, SPICE) for
video description evaluation.
"""

import json
import os
import tempfile
import csv
from typing import Dict, List, Any

# Note: These imports require installation:
# pip install git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI
# pip install git+https://github.com/salaniz/pycocoevalcap.git
try:
    from pycocoevalcap.eval import COCOEvalCap
    from pycocotools.coco import COCO
    COCO_AVAILABLE = True
except ImportError:
    print("⚠️ COCO evaluation tools not available. Install with:")
    print("pip install git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI")
    print("pip install git+https://github.com/salaniz/pycocoevalcap.git")
    COCO_AVAILABLE = False

def convert_ground_truth_format(input_path: str) -> Dict[str, List[str]]:
    """Convert ground truth JSON to COCO format"""
    with open(input_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    
    converted = {}
    for vid, val in raw.items():
        # Sometimes value is a JSON string, sometimes dict
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except Exception:
                continue
        
        desc = val.get("Revised_Desc", "") if isinstance(val, dict) else str(val)
        vid_clean = vid.replace(".mp4", "")
        
        if desc.strip():
            converted[vid_clean] = [desc]
    
    return converted

def convert_generated_format(input_path: str) -> Dict[str, str]:
    """Convert generated descriptions JSON to evaluation format"""
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle different JSON structures
    if 'results' in data:
        data = data['results']
    
    out = {}
    for vid, val in data.items():
        if isinstance(val, dict):
            caption = val.get("generated_description", val.get("Audio_Description", ""))
        else:
            caption = str(val)
        
        if caption.strip():
            out[vid] = caption
    
    return out

def prepare_coco_format(gts_dict: Dict[str, List[str]], gen_dict: Dict[str, str]):
    """Prepare data in COCO evaluation format"""
    images, annotations, results = [], [], []
    vid_to_idx = {}
    
    # Create images and annotations for ground truth
    for i, (video_id, refs) in enumerate(gts_dict.items()):
        vid_to_idx[video_id] = i
        images.append({"id": i, "file_name": video_id})
        
        for j, caption in enumerate(refs):
            annotations.append({
                "image_id": i,
                "id": j,
                "caption": caption
            })
    
    # Create results for generated descriptions
    for video_id, caption in gen_dict.items():
        image_id = vid_to_idx.get(video_id)
        if image_id is not None:
            results.append({
                "image_id": image_id,
                "caption": caption
            })
    
    return images, annotations, results

def evaluate_cider_spice(gt_path: str, gen_path: str) -> Dict[str, float]:
    """Evaluate CIDEr and SPICE metrics"""
    if not COCO_AVAILABLE:
        print("❌ COCO evaluation tools not available")
        return {}
    
    gts_dict = convert_ground_truth_format(gt_path)
    gen_dict = convert_generated_format(gen_path)
    images, annotations, results = prepare_coco_format(gts_dict, gen_dict)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        gt_file = os.path.join(tmpdir, 'gt.json')
        res_file = os.path.join(tmpdir, 'res.json')
        
        # Create COCO ground truth format
        coco_gt_data = {
            "images": images,
            "annotations": annotations,
            "type": "captions",
            "licenses": [],
            "info": {}
        }
        
        # Save temporary files
        with open(gt_file, 'w', encoding='utf-8') as f:
            json.dump(coco_gt_data, f)
        
        with open(res_file, 'w', encoding='utf-8') as f:
            json.dump(results, f)
        
        # Run COCO evaluation
        coco = COCO(gt_file)
        cocoRes = coco.loadRes(res_file)
        cocoEval = COCOEvalCap(coco, cocoRes)
        cocoEval.evaluate()
        
        print("\n✅ CIDEr & SPICE Evaluation:")
        metrics_results = {}
        for metric in ['CIDEr', 'SPICE']:
            score = cocoEval.eval[metric]
            print(f"{metric}: {score:.4f}")
            metrics_results[metric] = score
        
        return metrics_results

def evaluate_and_save_metrics(gt_path: str, gen_path: str, out_csv: str = "caption_metrics.csv") -> Dict[str, float]:
    """Evaluate all available metrics and save to CSV"""
    if not COCO_AVAILABLE:
        print("❌ COCO evaluation tools not available")
        return {}
    
    gts_dict = convert_ground_truth_format(gt_path)
    gen_dict = convert_generated_format(gen_path)
    images, annotations, results = prepare_coco_format(gts_dict, gen_dict)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        gt_file = os.path.join(tmpdir, 'gt.json')
        res_file = os.path.join(tmpdir, 'res.json')
        
        coco_gt_data = {
            "images": images,
            "annotations": annotations,
            "type": "captions",
            "licenses": [],
            "info": {}
        }
        
        with open(gt_file, 'w', encoding='utf-8') as f:
            json.dump(coco_gt_data, f)
        
        with open(res_file, 'w', encoding='utf-8') as f:
            json.dump(results, f)
        
        coco = COCO(gt_file)
        cocoRes = coco.loadRes(res_file)
        cocoEval = COCOEvalCap(coco, cocoRes)
        cocoEval.evaluate()
        
        # Print and save all metrics
        print("\n✅ Evaluation Metrics:")
        metrics = list(cocoEval.eval.keys())
        csv_rows = [["Metric", "Score"]]
        results_dict = {}
        
        for metric in metrics:
            score = cocoEval.eval[metric]
            print(f"{metric}: {score:.4f}")
            csv_rows.append([metric, score])
            results_dict[metric] = score
        
        # Write to CSV
        with open(out_csv, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerows(csv_rows)
        
        print(f"\n💾 CSV saved as: {out_csv}")
        return results_dict

def main():
    """Main function for command line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate video descriptions using COCO metrics")
    parser.add_argument("--ground_truth", type=str, required=True, help="Path to ground truth JSON file")
    parser.add_argument("--generated", type=str, required=True, help="Path to generated descriptions JSON file")
    parser.add_argument("--output", type=str, default="caption_metrics.csv", help="Output CSV file")
    parser.add_argument("--metrics_only", action="store_true", help="Only calculate CIDEr and SPICE")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.ground_truth):
        print(f"❌ Ground truth file not found: {args.ground_truth}")
        return
    
    if not os.path.exists(args.generated):
        print(f"❌ Generated file not found: {args.generated}")
        return
    
    if args.metrics_only:
        results = evaluate_cider_spice(args.ground_truth, args.generated)
    else:
        results = evaluate_and_save_metrics(args.ground_truth, args.generated, args.output)
    
    if results:
        print(f"\n🎉 Evaluation completed successfully!")
        print(f"📊 Results: {results}")
    else:
        print(f"\n❌ Evaluation failed!")

if __name__ == "__main__":
    main()