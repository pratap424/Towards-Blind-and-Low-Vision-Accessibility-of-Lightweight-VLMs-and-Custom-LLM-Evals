#!/bin/bash

# Evaluation script for BLV Accessibility VLMs
# This script runs the complete evaluation pipeline

echo "🎯 Starting BLV Accessibility VLMs Evaluation Pipeline"

# Configuration
GROUND_TRUTH_AVCAPS="data/ground_truth/AvCaps_Qwen.json"
GROUND_TRUTH_CHARADES="data/ground_truth/Charades_Qwen.json"
RESULTS_DIR="data/results"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Check if required files exist
if [ ! -f "$GROUND_TRUTH_AVCAPS" ]; then
    echo "❌ AVCaps ground truth file not found: $GROUND_TRUTH_AVCAPS"
    exit 1
fi

if [ ! -f "$GROUND_TRUTH_CHARADES" ]; then
    echo "❌ Charades ground truth file not found: $GROUND_TRUTH_CHARADES"
    exit 1
fi

# Function to run evaluation
run_evaluation() {
    local model_results=$1
    local ground_truth=$2
    local dataset_name=$3
    local output_file=$4
    
    echo "📊 Evaluating $dataset_name dataset..."
    echo "   Model results: $model_results"
    echo "   Ground truth: $ground_truth"
    echo "   Output: $output_file"
    
    python src/evaluation/video_description_generator.py \
        --ground_truth "$ground_truth" \
        --model_generated "$model_results" \
        --output "$output_file"
    
    if [ $? -eq 0 ]; then
        echo "✅ $dataset_name evaluation completed successfully"
    else
        echo "❌ $dataset_name evaluation failed"
    fi
}

# Check for model results files
echo "🔍 Looking for model results files..."

# AVCaps evaluations
if [ -f "prompt_AD_HA_AVCaps.json" ]; then
    echo "📁 Found AVCaps results: prompt_AD_HA_AVCaps.json"
    run_evaluation "prompt_AD_HA_AVCaps.json" "$GROUND_TRUTH_AVCAPS" "AVCaps" "$RESULTS_DIR/avcaps/evaluation_${TIMESTAMP}.json"
fi

if [ -f "avcaps_smol2b_descriptions_PADH.json" ]; then
    echo "📁 Found AVCaps results: avcaps_smol2b_descriptions_PADH.json"
    run_evaluation "avcaps_smol2b_descriptions_PADH.json" "$GROUND_TRUTH_AVCAPS" "AVCaps-PADH" "$RESULTS_DIR/avcaps/evaluation_padh_${TIMESTAMP}.json"
fi

# Charades evaluations
if [ -f "prompt+HA+AD(charades).json" ]; then
    echo "📁 Found Charades results: prompt+HA+AD(charades).json"
    run_evaluation "prompt+HA+AD(charades).json" "$GROUND_TRUTH_CHARADES" "Charades" "$RESULTS_DIR/charades/evaluation_${TIMESTAMP}.json"
fi

if [ -f "charades_smol2b_descriptions_with_PADH.csv" ]; then
    echo "📁 Found Charades results: charades_smol2b_descriptions_with_PADH.csv"
    run_evaluation "charades_smol2b_descriptions_with_PADH.csv" "$GROUND_TRUTH_CHARADES" "Charades-PADH" "$RESULTS_DIR/charades/evaluation_padh_${TIMESTAMP}.json"
fi

echo "🎉 Evaluation pipeline completed!"
echo "📊 Results saved in: $RESULTS_DIR"