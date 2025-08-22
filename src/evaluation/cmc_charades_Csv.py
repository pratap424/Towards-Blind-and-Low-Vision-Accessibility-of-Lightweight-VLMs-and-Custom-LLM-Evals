#!/usr/bin/env python3

"""
Complete Video Description Quality Evaluation Script
Evaluates model-generated descriptions against ground truth using GPT OSS 20B

Modified to work with:
- charades_smol2b_descriptions_with_PADH.csv (model generated)
- Charades_Qwen.json (ground truth)

Uses BOTH Multi-Context BLV AND Navigational Assistance Evaluation Frameworks
"""

import json
import requests
import time
import os
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
import argparse
import pandas as pd

class VideoDescriptionEvaluator:
    """
    Complete video description evaluator using GPT OSS 20B
    Evaluates based on BOTH frameworks:
    1. Multi-Context BLV: Spatial Orientation, Social Interaction, Action & Event, Aesthetic/Atmospheric
    2. Navigational Assistance: Descriptiveness, Objectivity, Accuracy, Clarity
    """

    def __init__(self, ollama_url="http://localhost:11434"):
        self.ollama_url = ollama_url
        self.model_name = "gpt-oss:20b"
        print(f"🚀 Video Description Evaluator initialized")
        print(f"🔗 Ollama URL: {ollama_url}")
        print(f"🤖 Model: {self.model_name}")

    def create_evaluation_prompt(self, desc_gt: str, desc_can: str) -> str:
        """Create the comprehensive evaluation prompt combining both BLV and Navigational frameworks"""
        prompt = f"""You are an expert in accessibility and inclusive video description for blind and low vision (BLV) users.

Your task is to evaluate the following video description using TWO comprehensive evaluation frameworks for its effectiveness in serving BLV user needs. Compare the model-generated description against the ground truth description provided.

**GROUND TRUTH DESCRIPTION:** {desc_gt}

**MODEL-GENERATED DESCRIPTION:** {desc_can}

**EVALUATION FRAMEWORK 1: MULTI-CONTEXT BLV EVALUATION**

Evaluate the model-generated description against ground truth across the following four BLV contexts:

**1. SPATIAL ORIENTATION CONTEXT**
Focus: positions, distances, pathways, object arrangement
- Clear description of spatial layout (room shapes, open areas, boundaries, zones)
- Explicit locations and distances of key objects, furniture, doors, windows, obstacles
- Orientation cues (left/right, near/far, relative positioning to landmarks)
- Mention of potential hazards (steps, low tables, moving people/animals)
- Information about accessible pathways, routes, or directional cues
- Clarity of transitions between spaces or zones

**2. SOCIAL INTERACTION CONTEXT**
Focus: who is present, expressions, gestures, interpersonal actions
- Number and identification of people present
- Facial expressions, emotions, and mood indicators
- Body language, gestures, and posture descriptions
- Eye contact, attention direction, and social cues
- Interpersonal proximity and social positioning
- Group dynamics and interpersonal relationships

**3. ACTION & EVENT CONTEXT**
Focus: actions, processes, temporal order, cause-effect relationships
- Specific actions and activities being performed
- Temporal sequence and chronological order of events
- Process descriptions and step-by-step activities
- Cause-and-effect relationships between events
- Movement patterns and directional changes
- Completion or interruption of actions

**4. AESTHETIC/ATMOSPHERIC CONTEXT**
Focus: lighting, color, mood, style
- Lighting conditions, quality, and sources
- Color schemes, palettes, and dominant hues
- Visual mood and emotional atmosphere
- Artistic or stylistic qualities
- Environmental ambiance and setting tone
- Texture, pattern, and surface descriptions

**For Framework 1, rate each context from 1 (poor) to 10 (excellent):**

**SPATIAL ORIENTATION CONTEXT:**
- **Spatial Accuracy:** How precisely are positions, distances, and arrangements described?
- **Completeness of Layout:** Does the description cover all major spatial elements?
- **Clarity:** Are spatial references clear and unambiguous for navigation?

**SOCIAL INTERACTION CONTEXT:**
- **Accuracy of People Description:** How accurately are individuals and characteristics described?
- **Emotional Cue Coverage:** Are expressions, gestures, and social dynamics adequately captured?

**ACTION & EVENT CONTEXT:**
- **Accuracy:** How precisely are actions and activities described?
- **Sequence Clarity:** Is the temporal order and progression clearly conveyed?
- **Coverage of Major Events:** Are all significant actions and events included?

**AESTHETIC/ATMOSPHERIC CONTEXT:**
- **Vividness:** How effectively does the description convey visual mood and ambiance?
- **Relevance:** Are lighting, color, and style descriptions meaningful and purposeful?
- **Subtlety without Speculation:** Are aesthetic elements described factually without excessive interpretation?

**EVALUATION FRAMEWORK 2: NAVIGATIONAL ASSISTANCE EVALUATION**

Focus your evaluation on information relevant to navigational accessibility, including:
- Clear description of spatial layout (room shapes, open areas, boundaries, and zones)
- Explicit locations and distances of key objects, furniture, doors, windows, and obstacles
- Orientation cues (e.g., left/right, near/far, relative positioning to landmarks)
- Mention of potential hazards (e.g., steps, low tables, moving people/animals)
- Information about accessible pathways, routes, or directional cues
- Clarity of transitions between spaces or zones
- Absence of unnecessary or distracting information for navigation purposes

**For Framework 2, rate each metric from 1 (poor) to 10 (excellent):**
- **Descriptiveness:** How well are locations, paths, and obstacles detailed for navigation?
- **Objectivity:** Are only observable spatial facts provided, with no assumptions?
- **Accuracy:** Is the spatial information correct and reliable?
- **Clarity:** Is the navigation information easy to follow, unambiguous, and actionable?

Return the result as a string format dictionary with the following structure:

{{"Framework1_Spatial_Orientation_Score": [Average of 3 spatial metrics out of 10], "Framework1_Social_Interaction_Score": [Average of 2 social metrics out of 10], "Framework1_Action_Event_Score": [Average of 3 action metrics out of 10], "Framework1_Aesthetic_Atmospheric_Score": [Average of 3 aesthetic metrics out of 10], "Framework1_Overall_Score": [Average of all four context scores out of 10], "Framework2_Descriptiveness_Score": [Score out of 10], "Framework2_Objectivity_Score": [Score out of 10], "Framework2_Accuracy_Score": [Score out of 10], "Framework2_Clarity_Score": [Score out of 10], "Framework2_Overall_Score": [Average of 4 navigational metrics out of 10], "Combined_Overall_Score": [Average of both framework overall scores out of 10], "Strengths": "Key areas where model description matches or exceeds ground truth", "Weaknesses": "Critical gaps or inaccuracies compared to ground truth", "Recommendations": "Specific suggestions for improvement"}}

Provide your evaluation now:"""

        return prompt

    def query_gpt_oss(self, prompt: str) -> str:
        """Send prompt to GPT OSS 20B and get response"""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )

            if response.status_code == 200:
                return response.json()["response"]
            else:
                print(f"❌ Error from Ollama: HTTP {response.status_code}")
                return f"Error: HTTP {response.status_code}"

        except Exception as e:
            print(f"❌ Error connecting to Ollama: {str(e)}")
            return f"Error: {str(e)}"

    def parse_evaluation_response(self, response: str) -> Dict[str, Any]:
        """Parse the GPT response to extract both BLV context ratings and Navigational metrics"""
        try:
            # Initialize default values for both frameworks
            result = {
                # Framework 1: Multi-Context BLV
                "Framework1_Spatial_Orientation_Score": 0.0,
                "Framework1_Social_Interaction_Score": 0.0,
                "Framework1_Action_Event_Score": 0.0,
                "Framework1_Aesthetic_Atmospheric_Score": 0.0,
                "Framework1_Overall_Score": 0.0,
                # Framework 2: Navigational Assistance
                "Framework2_Descriptiveness_Score": 0.0,
                "Framework2_Objectivity_Score": 0.0,
                "Framework2_Accuracy_Score": 0.0,
                "Framework2_Clarity_Score": 0.0,
                "Framework2_Overall_Score": 0.0,
                # Combined
                "Combined_Overall_Score": 0.0,
                "Strengths": "No strengths identified",
                "Weaknesses": "No weaknesses identified",
                "Recommendations": "No recommendations provided"
            }

            # Try to find dictionary-like pattern in response
            dict_patterns = [
                r'\{[^}]*"Framework1_Spatial_Orientation_Score"[^}]*\}',
                r'\{.*?"Framework1_Spatial_Orientation_Score".*?\}',
                r'Framework1_Spatial_Orientation_Score.*?Recommendations.*?"[^"]*"'
            ]

            for pattern in dict_patterns:
                match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
                if match:
                    dict_str = match.group(0)
                    try:
                        # Clean up the string to make it valid JSON
                        dict_str = re.sub(r'(\w+):', r'"\1":', dict_str)
                        dict_str = re.sub(r':\s*(\d+\.?\d*)', r': \1', dict_str)
                        parsed_result = json.loads(dict_str)

                        # Ensure all scores are floats
                        score_keys = [
                            "Framework1_Spatial_Orientation_Score", "Framework1_Social_Interaction_Score",
                            "Framework1_Action_Event_Score", "Framework1_Aesthetic_Atmospheric_Score",
                            "Framework1_Overall_Score", "Framework2_Descriptiveness_Score",
                            "Framework2_Objectivity_Score", "Framework2_Accuracy_Score",
                            "Framework2_Clarity_Score", "Framework2_Overall_Score", "Combined_Overall_Score"
                        ]

                        for key in score_keys:
                            if key in parsed_result:
                                value = parsed_result[key]
                                if isinstance(value, (list, tuple)):
                                    result[key] = float(value[0]) if value else 0.0
                                elif isinstance(value, (int, float)):
                                    result[key] = float(value)
                                else:
                                    result[key] = self._extract_score_from_text(str(value))

                        # Extract text fields
                        for key in ["Strengths", "Weaknesses", "Recommendations"]:
                            if key in parsed_result:
                                result[key] = str(parsed_result[key])

                        break

                    except (json.JSONDecodeError, ValueError, IndexError):
                        continue

            # Fallback: Manual parsing if JSON parsing fails
            if all(result[key] == 0.0 for key in ["Framework1_Spatial_Orientation_Score", "Framework2_Descriptiveness_Score"]):
                # Framework 1 scores
                result["Framework1_Spatial_Orientation_Score"] = self._extract_score(response, "Framework1_Spatial_Orientation_Score")
                result["Framework1_Social_Interaction_Score"] = self._extract_score(response, "Framework1_Social_Interaction_Score")
                result["Framework1_Action_Event_Score"] = self._extract_score(response, "Framework1_Action_Event_Score")
                result["Framework1_Aesthetic_Atmospheric_Score"] = self._extract_score(response, "Framework1_Aesthetic_Atmospheric_Score")

                # Framework 2 scores
                result["Framework2_Descriptiveness_Score"] = self._extract_score(response, "Framework2_Descriptiveness_Score")
                result["Framework2_Objectivity_Score"] = self._extract_score(response, "Framework2_Objectivity_Score")
                result["Framework2_Accuracy_Score"] = self._extract_score(response, "Framework2_Accuracy_Score")
                result["Framework2_Clarity_Score"] = self._extract_score(response, "Framework2_Clarity_Score")

                # Calculate overall scores if not found
                if result["Framework1_Overall_Score"] == 0.0:
                    f1_scores = [result["Framework1_Spatial_Orientation_Score"], result["Framework1_Social_Interaction_Score"],
                                result["Framework1_Action_Event_Score"], result["Framework1_Aesthetic_Atmospheric_Score"]]
                    valid_f1_scores = [s for s in f1_scores if s > 0]
                    if valid_f1_scores:
                        result["Framework1_Overall_Score"] = sum(valid_f1_scores) / len(valid_f1_scores)

                if result["Framework2_Overall_Score"] == 0.0:
                    f2_scores = [result["Framework2_Descriptiveness_Score"], result["Framework2_Objectivity_Score"],
                                result["Framework2_Accuracy_Score"], result["Framework2_Clarity_Score"]]
                    valid_f2_scores = [s for s in f2_scores if s > 0]
                    if valid_f2_scores:
                        result["Framework2_Overall_Score"] = sum(valid_f2_scores) / len(valid_f2_scores)

                # Calculate combined overall score
                if result["Combined_Overall_Score"] == 0.0:
                    if result["Framework1_Overall_Score"] > 0 and result["Framework2_Overall_Score"] > 0:
                        result["Combined_Overall_Score"] = (result["Framework1_Overall_Score"] + result["Framework2_Overall_Score"]) / 2

                # Extract text patterns
                for field in ["Strengths", "Weaknesses", "Recommendations"]:
                    patterns = [
                        rf'"{field}":\s*"([^"]*)"',
                        rf'{field}:\s*([^\n]*)',
                        rf'{field.lower()}:\s*([^\n]*)'
                    ]

                    for pattern in patterns:
                        match = re.search(pattern, response, re.IGNORECASE)
                        if match:
                            result[field] = match.group(1).strip()
                            break

            # Ensure all scores are valid floats between 0-10
            all_score_keys = [
                "Framework1_Spatial_Orientation_Score", "Framework1_Social_Interaction_Score",
                "Framework1_Action_Event_Score", "Framework1_Aesthetic_Atmospheric_Score",
                "Framework1_Overall_Score", "Framework2_Descriptiveness_Score",
                "Framework2_Objectivity_Score", "Framework2_Accuracy_Score",
                "Framework2_Clarity_Score", "Framework2_Overall_Score", "Combined_Overall_Score"
            ]

            for key in all_score_keys:
                if not isinstance(result[key], (int, float)):
                    result[key] = 0.0
                result[key] = max(0.0, min(10.0, float(result[key])))

            return result

        except Exception as e:
            print(f"⚠️ Error parsing evaluation response: {e}")
            return {
                "Framework1_Spatial_Orientation_Score": 0.0,
                "Framework1_Social_Interaction_Score": 0.0,
                "Framework1_Action_Event_Score": 0.0,
                "Framework1_Aesthetic_Atmospheric_Score": 0.0,
                "Framework1_Overall_Score": 0.0,
                "Framework2_Descriptiveness_Score": 0.0,
                "Framework2_Objectivity_Score": 0.0,
                "Framework2_Accuracy_Score": 0.0,
                "Framework2_Clarity_Score": 0.0,
                "Framework2_Overall_Score": 0.0,
                "Combined_Overall_Score": 0.0,
                "Strengths": "Error parsing response",
                "Weaknesses": f"Error parsing response: {str(e)}",
                "Recommendations": "Unable to provide recommendations due to parsing error"
            }

    def _extract_score(self, text: str, metric: str) -> float:
        """Extract score for a specific metric from text"""
        patterns = [
            rf'{metric}"?\s*:?\s*(\d+\.?\d*)',
            rf'{metric}.*?(\d+\.?\d*)',
            rf'(\d+\.?\d*).*?{metric}'
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                return min(10.0, max(0.0, score))
        return 0.0

    def _extract_score_from_text(self, text: str) -> float:
        """Extract a single score from text string"""
        numbers = re.findall(r'\d+\.?\d*', text)
        if numbers:
            score = float(numbers[0])
            return max(0.0, min(10.0, score))
        return 0.0

    def load_ground_truth_data(self, file_path: str) -> Dict[str, str]:
        """Load ground truth data from Charades_Qwen.json"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            processed_data = {}
            for key, value in data.items():
                try:
                    # Remove .mp4 extension to get video_id if present
                    video_id = key.replace('.mp4', '') if key.endswith('.mp4') else key
                    
                    # Parse the JSON string if it's a JSON string
                    if isinstance(value, str) and value.startswith('{'):
                        parsed_value = json.loads(value)
                        if isinstance(parsed_value, dict) and 'Revised_Desc' in parsed_value:
                            processed_data[video_id] = parsed_value['Revised_Desc']
                        else:
                            processed_data[video_id] = str(parsed_value)
                    else:
                        processed_data[video_id] = str(value)
                        
                except Exception as e:
                    print(f"⚠️ Warning: Could not parse ground truth for {key}: {e}")
                    processed_data[video_id] = str(value)

            print(f"✅ Loaded {len(processed_data)} ground truth descriptions")
            return processed_data

        except Exception as e:
            print(f"❌ Error loading ground truth file {file_path}: {e}")
            return {}

    def load_model_generated_data(self, file_path: str) -> List[Dict[str, Any]]:
        """Load model generated data from charades_smol2b_descriptions_with_PADH.csv"""
        try:
            # Load the JSON file (despite .csv extension, it's actually a JSON file)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            processed_data = []
            
            # The file contains a list of dictionaries
            if isinstance(data, list):
                for entry in data:
                    try:
                        video_file = entry.get('video_file', '')
                        video_id = entry.get('video_id', '')
                        
                        # If video_id is empty, extract it from video_file
                        if not video_id and video_file:
                            video_id = video_file.replace('.mp4', '') if video_file.endswith('.mp4') else video_file
                        
                        # Clean video_id (remove .mp4 if present)
                        clean_video_id = video_id.replace('.mp4', '') if video_id.endswith('.mp4') else video_id
                        
                        processed_entry = {
                            'video_id': clean_video_id,
                            'video_file': video_file,
                            'Audio_Description': entry.get('Audio_Description', ''),
                            'Video_Category': entry.get('Video_Category', 'Unknown'),
                            'Ground_Truth': entry.get('Ground_Truth', '')  # This field exists but we'll use Charades_Qwen.json instead
                        }
                        
                        processed_data.append(processed_entry)
                        
                    except Exception as e:
                        print(f"⚠️ Warning: Could not parse model entry: {e}")
                        continue
            else:
                print(f"❌ Error: Expected list format in CSV file, got {type(data)}")
                return []
            
            print(f"✅ Loaded {len(processed_data)} model-generated descriptions")
            return processed_data

        except Exception as e:
            print(f"❌ Error loading model generated file {file_path}: {e}")
            return []

    def create_evaluation_pairs(self, ground_truth_data: Dict[str, str],
                               model_data: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Create pairs of ground truth and model generated descriptions"""
        pairs = []
        
        for entry in model_data:
            video_id = entry.get('video_id', '')
            model_desc = entry.get('Audio_Description', '')

            if video_id in ground_truth_data:
                pairs.append({
                    'video_id': video_id,
                    'video_file': entry.get('video_file', ''),
                    'ground_truth': ground_truth_data[video_id],
                    'model_generated': model_desc,
                    'video_category': entry.get('Video_Category', 'Unknown')
                })
            else:
                print(f"⚠️ Warning: No ground truth found for video_id: {video_id}")

        print(f"✅ Created {len(pairs)} evaluation pairs")
        return pairs

    def evaluate_single_pair(self, pair: Dict[str, str]) -> Dict[str, Any]:
        """Evaluate a single description pair using both frameworks"""
        video_id = pair['video_id']
        try:
            # Create evaluation prompt
            prompt = self.create_evaluation_prompt(
                pair['ground_truth'],
                pair['model_generated']
            )

            # Get evaluation from GPT OSS 20B
            print(f"🧠 Evaluating {video_id}...")
            response = self.query_gpt_oss(prompt)

            # Parse response
            evaluation = self.parse_evaluation_response(response)

            # Add metadata
            result = {
                'video_id': video_id,
                'video_file': pair.get('video_file', ''),
                'video_category': pair['video_category'],
                'ground_truth': pair['ground_truth'],
                'model_generated': pair['model_generated'],
                'evaluation': evaluation,
                'raw_response': response,
                'timestamp': datetime.now().isoformat()
            }

            return result

        except Exception as e:
            print(f"❌ Error evaluating {video_id}: {str(e)}")
            return {
                'video_id': video_id,
                'video_file': pair.get('video_file', ''),
                'video_category': pair['video_category'],
                'ground_truth': pair['ground_truth'],
                'model_generated': pair['model_generated'],
                'evaluation': {
                    "Framework1_Spatial_Orientation_Score": 0.0,
                    "Framework1_Social_Interaction_Score": 0.0,
                    "Framework1_Action_Event_Score": 0.0,
                    "Framework1_Aesthetic_Atmospheric_Score": 0.0,
                    "Framework1_Overall_Score": 0.0,
                    "Framework2_Descriptiveness_Score": 0.0,
                    "Framework2_Objectivity_Score": 0.0,
                    "Framework2_Accuracy_Score": 0.0,
                    "Framework2_Clarity_Score": 0.0,
                    "Framework2_Overall_Score": 0.0,
                    "Combined_Overall_Score": 0.0,
                    'Strengths': "Error during evaluation",
                    'Weaknesses': f"Error during evaluation: {str(e)}",
                    'Recommendations': "Unable to provide recommendations due to error"
                },
                'raw_response': f"Error: {str(e)}",
                'timestamp': datetime.now().isoformat()
            }

    def calculate_statistics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate evaluation statistics for both frameworks"""
        # Filter valid results (scores > 0)
        valid_results = []
        for r in results:
            eval_data = r.get('evaluation', {})
            if all(isinstance(eval_data.get(key, 0), (int, float)) and eval_data.get(key, 0) > 0
                   for key in ['Framework1_Spatial_Orientation_Score', 'Framework2_Descriptiveness_Score']):
                valid_results.append(eval_data)

        if not valid_results:
            return {
                'total_videos': len(results),
                'valid_evaluations': 0,
                'framework1_average_scores': {
                    'Spatial_Orientation_Score': 0.0,
                    'Social_Interaction_Score': 0.0,
                    'Action_Event_Score': 0.0,
                    'Aesthetic_Atmospheric_Score': 0.0,
                    'Overall_Score': 0.0
                },
                'framework2_average_scores': {
                    'Descriptiveness_Score': 0.0,
                    'Objectivity_Score': 0.0,
                    'Accuracy_Score': 0.0,
                    'Clarity_Score': 0.0,
                    'Overall_Score': 0.0
                },
                'combined_overall_score': 0.0,
                'score_distribution': {},
                'category_breakdown': {}
            }

        # Calculate averages for both frameworks
        count = len(valid_results)

        # Framework 1 averages
        f1_avg_spatial = sum(r['Framework1_Spatial_Orientation_Score'] for r in valid_results) / count
        f1_avg_social = sum(r['Framework1_Social_Interaction_Score'] for r in valid_results) / count
        f1_avg_action = sum(r['Framework1_Action_Event_Score'] for r in valid_results) / count
        f1_avg_aesthetic = sum(r['Framework1_Aesthetic_Atmospheric_Score'] for r in valid_results) / count
        f1_overall_avg = sum(r['Framework1_Overall_Score'] for r in valid_results) / count

        # Framework 2 averages
        f2_avg_desc = sum(r['Framework2_Descriptiveness_Score'] for r in valid_results) / count
        f2_avg_obj = sum(r['Framework2_Objectivity_Score'] for r in valid_results) / count
        f2_avg_acc = sum(r['Framework2_Accuracy_Score'] for r in valid_results) / count
        f2_avg_clarity = sum(r['Framework2_Clarity_Score'] for r in valid_results) / count
        f2_overall_avg = sum(r['Framework2_Overall_Score'] for r in valid_results) / count

        # Combined overall average
        combined_overall_avg = sum(r['Combined_Overall_Score'] for r in valid_results) / count

        return {
            'total_videos': len(results),
            'valid_evaluations': count,
            'framework1_average_scores': {
                'Spatial_Orientation_Score': round(f1_avg_spatial, 3),
                'Social_Interaction_Score': round(f1_avg_social, 3),
                'Action_Event_Score': round(f1_avg_action, 3),
                'Aesthetic_Atmospheric_Score': round(f1_avg_aesthetic, 3),
                'Overall_Score': round(f1_overall_avg, 3)
            },
            'framework2_average_scores': {
                'Descriptiveness_Score': round(f2_avg_desc, 3),
                'Objectivity_Score': round(f2_avg_obj, 3),
                'Accuracy_Score': round(f2_avg_acc, 3),
                'Clarity_Score': round(f2_avg_clarity, 3),
                'Overall_Score': round(f2_overall_avg, 3)
            },
            'combined_overall_score': round(combined_overall_avg, 3)
        }

    def run_complete_evaluation(self, ground_truth_file: str, model_generated_file: str,
                               output_file: Optional[str] = None,
                               max_evaluations: Optional[int] = None) -> Dict[str, Any]:
        """Run complete evaluation process with both frameworks"""
        print(f"\n{'='*80}")
        print("🎯 STARTING COMPLETE DUAL-FRAMEWORK BLV VIDEO DESCRIPTION EVALUATION")
        print(f"{'='*80}")

        # Load data files
        print("\n📁 Loading data files...")
        ground_truth_data = self.load_ground_truth_data(ground_truth_file)
        model_data = self.load_model_generated_data(model_generated_file)

        if not ground_truth_data or not model_data:
            print("❌ Failed to load data files")
            return {}

        # Create evaluation pairs
        pairs = self.create_evaluation_pairs(ground_truth_data, model_data)
        if not pairs:
            print("❌ No valid evaluation pairs found")
            return {}

        # Limit evaluations if specified
        if max_evaluations:
            pairs = pairs[:max_evaluations]
            print(f"🔢 Limiting to {max_evaluations} evaluations")

        # Run evaluations
        print(f"\n🔄 Starting evaluation of {len(pairs)} pairs...")
        results = []
        start_time = time.time()

        for i, pair in enumerate(pairs):
            print(f"\n{'='*60}")
            print(f"📹 Progress: {i+1}/{len(pairs)} - {pair['video_id']}")
            print(f"{'='*60}")

            result = self.evaluate_single_pair(pair)
            results.append(result)

            # Print quick summary
            eval_scores = result.get('evaluation', {})
            if all(isinstance(eval_scores.get(key, 0), (int, float)) and eval_scores.get(key, 0) > 0
                   for key in ['Framework1_Overall_Score', 'Framework2_Overall_Score']):
                f1_score = eval_scores.get('Framework1_Overall_Score', 0)
                f2_score = eval_scores.get('Framework2_Overall_Score', 0)
                combined_score = eval_scores.get('Combined_Overall_Score', 0)
                print(f"📊 Framework 1 (BLV Contexts): {f1_score:.1f}/10")
                print(f"📊 Framework 2 (Navigation): {f2_score:.1f}/10")
                print(f"📊 Combined Score: {combined_score:.1f}/10")
            else:
                print("❌ Evaluation failed or returned invalid scores")

            # Small delay to be gentle on the API
            time.sleep(1)

        # Calculate statistics
        print(f"\n📈 Calculating statistics...")
        statistics = self.calculate_statistics(results)

        # Prepare final results
        final_results = {
            'evaluation_metadata': {
                'ground_truth_file': ground_truth_file,
                'model_generated_file': model_generated_file,
                'evaluation_date': datetime.now().isoformat(),
                'total_time_seconds': round(time.time() - start_time, 2),
                'evaluator_model': self.model_name,
                'ollama_url': self.ollama_url,
                'evaluation_framework': 'Dual Framework: Multi-Context BLV + Navigational Assistance'
            },
            'statistics': statistics,
            'individual_results': results
        }

        # Save results
        if not output_file:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"dual_framework_evaluation_results_{timestamp}.json"

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(final_results, f, indent=2, ensure_ascii=False)
            print(f"💾 Results saved to: {output_file}")
        except Exception as e:
            print(f"❌ Error saving results: {e}")

        # Print final summary
        self.print_final_summary(statistics, time.time() - start_time)

        return final_results

    def print_final_summary(self, statistics: Dict[str, Any], total_time: float):
        """Print final evaluation summary for both frameworks"""
        print(f"\n{'='*80}")
        print("🎉 DUAL-FRAMEWORK BLV EVALUATION COMPLETED!")
        print(f"{'='*80}")
        print(f"⏱️ Total Time: {total_time/60:.1f} minutes")
        print(f"📊 Total Videos: {statistics['total_videos']}")
        print(f"✅ Valid Evaluations: {statistics['valid_evaluations']}")
        print(f"❌ Failed Evaluations: {statistics['total_videos'] - statistics['valid_evaluations']}")

        if statistics['valid_evaluations'] > 0:
            f1_scores = statistics['framework1_average_scores']
            f2_scores = statistics['framework2_average_scores']

            print(f"\n📈 FRAMEWORK 1 - MULTI-CONTEXT BLV SCORES:")
            print(f" 🗺️ Spatial Orientation: {f1_scores['Spatial_Orientation_Score']:.3f}/10")
            print(f" 👥 Social Interaction: {f1_scores['Social_Interaction_Score']:.3f}/10")
            print(f" 🎬 Action & Event: {f1_scores['Action_Event_Score']:.3f}/10")
            print(f" 🎨 Aesthetic/Atmospheric: {f1_scores['Aesthetic_Atmospheric_Score']:.3f}/10")
            print(f" 📊 Framework 1 Overall: {f1_scores['Overall_Score']:.3f}/10")

            print(f"\n🧭 FRAMEWORK 2 - NAVIGATIONAL ASSISTANCE SCORES:")
            print(f" 📝 Descriptiveness: {f2_scores['Descriptiveness_Score']:.3f}/10")
            print(f" 🎯 Objectivity: {f2_scores['Objectivity_Score']:.3f}/10")
            print(f" ✅ Accuracy: {f2_scores['Accuracy_Score']:.3f}/10")
            print(f" 💡 Clarity: {f2_scores['Clarity_Score']:.3f}/10")
            print(f" 📊 Framework 2 Overall: {f2_scores['Overall_Score']:.3f}/10")

            print(f"\n🏆 COMBINED EVALUATION SCORE: {statistics['combined_overall_score']:.3f}/10")

        print(f"{'='*80}")


def main():
    """Main function with updated default file paths for charades_smol2b and charades_qwen"""
    parser = argparse.ArgumentParser(
        description="Complete Dual-Framework BLV Video Description Quality Evaluation System"
    )

    parser.add_argument(
        "--ground_truth",
        type=str,
        default="/home/dl/Downloads/Charades_Qwen.json",
        help="Path to ground truth JSON file (Charades_Qwen.json)"
    )

    parser.add_argument(
        "--model_generated",
        type=str,
        default="/home/dl/Downloads/charades_smol2b_descriptions_with_PADH.csv",
        help="Path to model generated descriptions CSV file (charades_smol2b_descriptions_with_PADH.csv)"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON file path (optional)"
    )

    parser.add_argument(
        "--max_evaluations",
        type=int,
        help="Maximum number of evaluations to run (for testing)"
    )

    parser.add_argument(
        "--ollama_url",
        type=str,
        default="http://localhost:11434",
        help="Ollama server URL"
    )

    args = parser.parse_args()

    # Check if files exist
    if not os.path.exists(args.ground_truth):
        print(f"❌ Ground truth file not found: {args.ground_truth}")
        return

    if not os.path.exists(args.model_generated):
        print(f"❌ Model generated file not found: {args.model_generated}")
        return

    # Initialize evaluator
    try:
        evaluator = VideoDescriptionEvaluator(args.ollama_url)

        # Run complete evaluation
        results = evaluator.run_complete_evaluation(
            ground_truth_file=args.ground_truth,
            model_generated_file=args.model_generated,
            output_file=args.output,
            max_evaluations=args.max_evaluations
        )

        if results:
            print(f"\n🎉 Dual-Framework BLV Evaluation completed successfully!")
            print(f"📊 Check the output file for detailed results.")
        else:
            print(f"\n❌ Evaluation failed!")

    except KeyboardInterrupt:
        print(f"\n⚠️ Evaluation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
