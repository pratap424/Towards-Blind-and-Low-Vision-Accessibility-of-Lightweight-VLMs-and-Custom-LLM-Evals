#!/usr/bin/env python3

"""
SmolVLM2 Simplified AD-Compliant Video Description Generator for Charades Dataset
Uses System Prompt + AD Guidelines + Ground Truth from CSV file
Outputs all results to a single consolidated file
"""

import cv2
import time
import os
import numpy as np
import json
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Any
import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)
from PIL import Image
from scipy.signal import argrelextrema
import gc

# Configuration - Optimized for CPU Execution
DEVICE = "cpu"
MODEL_NAME = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
MAX_NEW_TOKENS = 1000
TEMPERATURE = 0.01

def smooth(x, window_len=13, window='hanning'):
    """Smooth the data using a window with requested size."""
    s = np.r_[2 * x[0] - x[window_len:1:-1],
              x, 2 * x[-1] - x[-1:-window_len:-1]]
    if window == 'flat':
        w = np.ones(window_len, 'd')
    else:
        w = getattr(np, window)(window_len)
    y = np.convolve(w / w.sum(), s, mode='same')
    return y[window_len - 1:-window_len + 1]

class Frame:
    def __init__(self, id, diff):
        self.id = id
        self.diff = diff

    def __lt__(self, other):
        return self.id < other.id

def extract_keyframes(video_path, max_frame=40):
    """Extract keyframes using optimized algorithm."""
    print("🎞️ Extracting keyframes...")
    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    curr_frame = None
    prev_frame = None
    frame_diffs = []
    frames = []

    success, frame = video.read()
    i = 0

    while success:
        luv = cv2.cvtColor(frame, cv2.COLOR_BGR2LUV)
        curr_frame = luv

        if curr_frame is not None and prev_frame is not None:
            diff = cv2.absdiff(curr_frame, prev_frame)
            diff_sum = np.sum(diff)
            diff_sum_mean = diff_sum / (diff.shape[0] * diff.shape[1])
            frame_diffs.append(diff_sum_mean)
            frame_obj = Frame(i, diff_sum_mean)
            frames.append(frame_obj)

        prev_frame = curr_frame
        i = i + 1
        success, frame = video.read()

    video.release()

    # Smoothing window size calculation
    if i / 10 > max_frame:
        len_window = i // max_frame + 1
    elif i / 10 < 5:
        len_window = i // 5
    else:
        len_window = 10

    # Compute keyframes
    keyframe_id_set = set()
    if len(frame_diffs) > 0:
        diff_array = np.array(frame_diffs)
        sm_diff_array = smooth(diff_array, len_window)
        frame_indexes = np.asarray(argrelextrema(sm_diff_array, np.greater))[0]

        for idx in frame_indexes:
            if idx > 0:
                keyframe_id_set.add(frames[idx - 1].id)

    if len(keyframe_id_set) == 0:
        step = max(1, total_frames // min(max_frame, 10))
        keyframe_id_set = set(range(0, total_frames, step))

    keyframe_id_set = sorted(list(keyframe_id_set))[:min(3, len(keyframe_id_set))]

    video = cv2.VideoCapture(video_path)
    keyframes = []
    success, frame = video.read()
    idx = 0

    while success and len(keyframes) < 3:
        if idx in keyframe_id_set:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            pil_image = pil_image.resize((448, 336))
            keyframes.append(pil_image)

        idx = idx + 1
        success, frame = video.read()

    video.release()
    print(f"✅ {len(keyframes)} keyframes extracted.")
    return keyframes

class SimplifiedADDescriber:
    """Simplified SmolVLM2 video describer using only System Prompt + AD Guidelines + Ground Truth."""

    def __init__(self):
        print("📦 Loading SmolVLM2 model for simplified processing...")
        self._load_model()

    def _load_model(self):
        """Load model for CPU execution."""
        try:
            self.processor = AutoProcessor.from_pretrained(MODEL_NAME)
            print("✓ Processor loaded successfully")

            # Load model for CPU without quantization
            self.model = AutoModelForImageTextToText.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            ).to(DEVICE)

            self.model_device = DEVICE
            self.model_dtype = torch.float32

            print(f"✓ Model loaded successfully")
            print(f"🔧 Model device: {self.model_device}")
            print(f"🔧 Model dtype: {self.model_dtype}")

        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise

    def generate_description(self, video_path: str, ground_truth: str, max_frames: int = 40):
        """
        Generate description using only System Prompt + AD Guidelines + Ground Truth.
        """
        try:
            print(f"\n🎬 Generating simplified description for: {Path(video_path).name}")
            print(f"📝 Using ground truth: {ground_truth[:100]}...")

            keyframes = extract_keyframes(video_path, max_frames)
            if not keyframes:
                return None

            selected_frames = keyframes[:min(80, len(keyframes))]

            # Complete AD Guidelines
            ad_guidelines = """Instructions:
Instruction #1. Avoid over-describing — do not include visual images that are not vital to the understanding or enjoyment of the scene.
Instruction #2. Description should not be opinionated unless content demands it.
Instruction #3. Choose level of detail based on plot relevance when describing scenes.
Instruction #4. Description should be informative and conversational, in present tense and third-person omniscient.
Instruction #5. The vocabulary should reflect the predominant language/accent of the program and should be consistent with the genre and tone of the content while also mindful of the target audience. Vocabulary used should ensure accuracy, clarity, and conciseness.
Instruction #6. Consider historical context and avoid words with negative connotations or bias.
Instruction #7. Pay attention to verbs — Choose vivid verbs over bland ones with adverbs.
Instruction #8. Use pronouns only when clear whom they refer to.
Instruction #9. Use comparisons for shapes and sizes with familiar and globally relevant objects.
Instruction #10. Maintain consistency in word choice, character qualities, and visual elements for all audio descriptions.
Instruction #11. Tone and vocabulary should match the target audience's age range.
Instruction #12. Ensure no errors in word selection, pronunciation, diction, or enunciation.
Instruction #13. Start with general context, then add details.
Instruction #14. Describe shape, size, texture, or color as appropriate to the content.
Instruction #15. Use first-person narrative for engagement if required to engage the audience.
Instruction #16. Use articles appropriately to introduce or refer to subjects.
Instruction #17. Prefer formal speech over colloquialisms, except where appropriate.
Instruction #18. When introducing new terms, objects, or actions, label them first, and then follow with the definitions.
Instruction #19. Describe objectively without personal interpretation or comment. Also, do not censor content.
Instruction #20. Deliver narration steadily and impersonally (but not monotonously), matching the program's tone.
Instruction #21. It can be important to add emotion, excitement, lightness of touch at different points. Adjust style for emotion and mood according to the program's genre.
Instruction #22. If it is children's content, tailor language and pace for children's TV, considering audience feedback.
Instruction #23. Do not alter, filter, or exclude content. You should describe what you see. Try to seek simplicity and succinctness in your description.
Instruction #24. Prioritize what is relevant when describing action as to not affect user experience.
Instruction #25. Include location, time, and weather conditions when relevant to the scene or plot.
Instruction #26. Focus on key content for learning and enjoyment when creating audio descriptions. This is so that the intention of the program is conveyed.
Instruction #27. When describing an instructional video/content, describe the sequence of activities first.
Instruction #28. For a dramatic production, include elements such as style, setting, focus, period, dress, facial features, objects, and aesthetics.
Instruction #29. Describe what is most essential for the viewer to know in order to follow, understand, and appreciate the intended learning outcomes of the video/content.
Instruction #30. The description should describe characters, locations, on-screen action, and on-screen information.
Instruction #31. Describe only what a sighted viewer can see.
Instruction #32. Describe main and key supporting characters' visual aspects relevant to identity and personality. Prioritize factual descriptions of traits like hair, skin, eyes, build, height, age, and visible disabilities. Ensure consistency and avoid singling out characters for specific traits.
Instruction #33. If unable to confirm or if not established in the plot, do not guess or assume racial, ethnic or gender identity.
Instruction #34. When naming characters for the first time, aim to include a descriptor before the name (e.g., "a bearded man, Jack").
Instruction #35. Description should convey facial expressions, body language and reactions.
Instruction #36. When important to the meaning/intent of content, describe race using currently-accepted terminology.
Instruction #37. Avoid identifying characters solely by gender expression unless it offers unique insights not apparent otherwise to low vision viewers.
Instruction #38. Describe character clothing if it enhances characterization, plot, setting, or genre enjoyment.
Instruction #39. If text on the screen is central to understanding, establish a pattern of on-screen words being read. This may include making an announcement, such as "Words appear".
Instruction #40. In the case of subtitles, the describer should read the translation after stating that a subtitle appears.
Instruction #41. When shot changes are critical to the understanding of the scene, indicate them by describing where the action is or where characters are present in the new shot.
Instruction #42. Provide description before the content rather than after."""

            # Simplified System Prompt: Prompt 1 + AD Guidelines + Ground Truth Reference
            system_prompt = f"""Imagine your role is to generate descriptions for videos to make them accessible to blind and low vision individuals. You will watch a sequence of keyframes from a video. Based on these keyframes, craft a description. You must follow all the given instructions. You should avoid any prefatory language, such as 'the video shows'.

{ad_guidelines}

Ground Truth Reference: "{ground_truth}"

Based on the keyframes provided and using the ground truth as reference, generate an enhanced audio description that follows all the guidelines above."""

            # Simple conversation - NO USER PROMPT, just system prompt + images
            conversation = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [{"type": "image"} for _ in selected_frames]
                }
            ]

            # Apply chat template and process inputs
            prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = self.processor(text=prompt, images=selected_frames, return_tensors="pt").to(DEVICE)

            print(f"🚀 Starting simplified generation on CPU...")

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    use_cache=True,
                    num_beams=1,
                    early_stopping=True
                )

            del inputs
            gc.collect()

            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            # Extract the final response
            if "Assistant:" in generated_text:
                description = generated_text.split("Assistant:")[-1].strip()
            else:
                description = generated_text.strip()

            return description

        except Exception as e:
            print(f"⚠️ Error processing {video_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def process_video(self, video_path: str, ground_truth: str, video_id: str) -> Dict[str, Any]:
        """Process video with simplified approach."""
        if not Path(video_path).exists():
            print(f"❌ Video file not found: {video_path}")
            return {}

        print(f"\n{'='*60}")
        print(f"🎥 PROCESSING: {Path(video_path).name}")
        print(f"📋 Video ID: {video_id}")
        print(f"📝 Ground Truth Length: {len(ground_truth)} characters")
        print(f"{'='*60}")

        results = {
            "video_id": video_id,
            "video_path": str(video_path),
            "video_name": Path(video_path).name,
            "method": "Simplified SmolVLM2 (System Prompt + AD Guidelines + Ground Truth)",
            "ground_truth": ground_truth,
            "generated_description": None,
            "status": "failed",
            "processing_time": None,
            "statistics": {}
        }

        start_time = time.time()
        description = self.generate_description(video_path, ground_truth)
        processing_time = time.time() - start_time

        results["processing_time"] = f"{processing_time:.2f} seconds"

        if description:
            results["generated_description"] = description
            results["status"] = "success"
            results["statistics"] = {
                "ground_truth_chars": len(ground_truth),
                "ground_truth_words": len(ground_truth.split()),
                "generated_chars": len(description),
                "generated_words": len(description.split()),
                "char_difference": len(description) - len(ground_truth)
            }
            print(f"✅ Success! Generated in {processing_time:.2f} seconds")
            print(f"📄 Preview: {description[:150]}...")
        else:
            print(f"❌ Failed to generate description")

        return results

def load_annotations(csv_path: str) -> Dict[str, str]:
    """Load video annotations from CSV file."""
    print(f"📋 Loading annotations from: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path)
        annotations = dict(zip(df['vedio_id'], df['descriptions']))
        print(f"✅ Loaded {len(annotations)} annotations")
        return annotations
    except Exception as e:
        print(f"❌ Error loading annotations: {e}")
        return {}

def find_video_files(videos_dir: str, video_id: str) -> Optional[str]:
    """Find video file for given video ID."""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    
    for ext in video_extensions:
        video_path = Path(videos_dir) / f"{video_id}{ext}"
        if video_path.exists():
            return str(video_path)
    
    return None

def save_consolidated_results(all_results: List[Dict], output_file: str):
    """Save all results to a single consolidated file."""
    # Calculate overall statistics
    successful_results = [r for r in all_results if r.get("status") == "success"]
    failed_results = [r for r in all_results if r.get("status") == "failed"]
    
    consolidated_data = {
        "metadata": {
            "total_videos_processed": len(all_results),
            "successful_videos": len(successful_results),
            "failed_videos": len(failed_results),
            "success_rate": len(successful_results) / len(all_results) * 100 if all_results else 0,
            "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_info": {
                "model_name": MODEL_NAME,
                "device": DEVICE,
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE
            }
        },
        "results": all_results
    }
    
    # Save as JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(consolidated_data, f, indent=2, ensure_ascii=False)
    
    # Also save as CSV for easier viewing
    csv_file = output_file.replace('.json', '.csv')
    
    # Prepare data for CSV
    csv_data = []
    for result in all_results:
        csv_row = {
            "video_id": result.get("video_id", ""),
            "video_name": result.get("video_name", ""),
            "status": result.get("status", ""),
            "processing_time": result.get("processing_time", ""),
            "ground_truth": result.get("ground_truth", ""),
            "generated_description": result.get("generated_description", ""),
        }
        
        # Add statistics if available
        stats = result.get("statistics", {})
        csv_row.update({
            "ground_truth_chars": stats.get("ground_truth_chars", ""),
            "ground_truth_words": stats.get("ground_truth_words", ""),
            "generated_chars": stats.get("generated_chars", ""),
            "generated_words": stats.get("generated_words", ""),
            "char_difference": stats.get("char_difference", "")
        })
        
        csv_data.append(csv_row)
    
    # Save CSV
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_file, index=False, encoding='utf-8')
    
    print(f"\n💾 Consolidated results saved to:")
    print(f"   📄 JSON: {output_file}")
    print(f"   📊 CSV:  {csv_file}")

def main():
    parser = argparse.ArgumentParser(
        description="Simplified SmolVLM2 AD-Compliant Video Description Generator for Charades Dataset"
    )
    parser.add_argument("videos_dir", type=str, help="Path to the directory containing video files")
    parser.add_argument("annotations_csv", type=str, help="Path to the CSV file with annotations")
    parser.add_argument("--output_file", type=str, default="./charades_descriptions.json", help="Single output file for all results")
    parser.add_argument("--max_videos", type=int, default=500, help="Maximum number of videos to process")
    parser.add_argument("--start_from", type=int, default=0, help="Start processing from this video index")

    args = parser.parse_args()

    # Load annotations
    annotations = load_annotations(args.annotations_csv)
    if not annotations:
        print("❌ No annotations loaded. Exiting.")
        return

    # Get list of video IDs
    video_ids = list(annotations.keys())
    total_videos = len(video_ids)
    
    print(f"📊 Total videos in dataset: {total_videos}")
    print(f"🎯 Processing up to {args.max_videos} videos starting from index {args.start_from}")

    # Slice the video list based on arguments
    end_idx = min(args.start_from + args.max_videos, total_videos)
    videos_to_process = video_ids[args.start_from:end_idx]
    
    print(f"🎬 Will process {len(videos_to_process)} videos")
    print(f"💾 All results will be saved to: {args.output_file}")

    try:
        describer = SimplifiedADDescriber()
        
        all_results = []
        success_count = 0
        failure_count = 0

        for i, video_id in enumerate(videos_to_process):
            print(f"\n🔄 Processing video {i+1}/{len(videos_to_process)}: {video_id}")
            
            # Find video file
            video_path = find_video_files(args.videos_dir, video_id)
            
            if not video_path:
                print(f"❌ Video file not found for ID: {video_id}")
                # Add failed entry to results
                failed_result = {
                    "video_id": video_id,
                    "video_path": "",
                    "video_name": "",
                    "method": "Simplified SmolVLM2 (System Prompt + AD Guidelines + Ground Truth)",
                    "ground_truth": annotations.get(video_id, ""),
                    "generated_description": None,
                    "status": "failed",
                    "processing_time": "0.00 seconds",
                    "error": "Video file not found"
                }
                all_results.append(failed_result)
                failure_count += 1
                continue
            
            # Get ground truth
            ground_truth = annotations[video_id]
            
            # Process video
            results = describer.process_video(video_path, ground_truth, video_id)
            
            if results.get("status") == "success":
                success_count += 1
            else:
                failure_count += 1
            
            all_results.append(results)
            
            # Save intermediate results every 50 videos
            if (i + 1) % 5 == 0:
                temp_file = args.output_file.replace('.json', f'_temp_{i+1}.json')
                save_consolidated_results(all_results, temp_file)
                print(f"🔄 Intermediate results saved to: {temp_file}")

        # Save final consolidated results
        save_consolidated_results(all_results, args.output_file)

        print(f"\n🎉 Processing complete!")
        print(f"📁 All results consolidated in: {args.output_file}")
        print(f"✅ Successful: {success_count}")
        print(f"❌ Failed: {failure_count}")
        print(f"📊 Success rate: {success_count / len(videos_to_process) * 100:.1f}%")

    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()