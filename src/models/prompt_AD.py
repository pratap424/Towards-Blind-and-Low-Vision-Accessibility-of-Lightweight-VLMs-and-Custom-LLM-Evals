#!/usr/bin/env python3

"""
SmolVLM2 AD-Compliant Video Description Generator (GPT4VAD Method)
Uses Prompt + AD Guidelines only (no human annotations)
Supports CSV file input for batch processing
Limited to 3-5 keyframes per video with checkpoint saving every 5 videos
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
MAX_NEW_TOKENS = 1500
TEMPERATURE = 0.01
MIN_KEYFRAMES = 3  # Minimum keyframes per video
MAX_KEYFRAMES = 5  # Maximum keyframes per video
CHECKPOINT_INTERVAL = 5  # Save checkpoint every 5 videos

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

def extract_keyframes(video_path, max_frame=5):
    """Extract keyframes using optimized algorithm - ensures 3-5 frames per video."""
    print(f"🎞️ Extracting keyframes (target: {MIN_KEYFRAMES}-{max_frame})...")
    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        print("❌ No frames found in video")
        video.release()
        return []
    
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

    # Ensure max_frame is within our limits
    max_frame = min(max_frame, MAX_KEYFRAMES)
    max_frame = max(max_frame, MIN_KEYFRAMES)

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

    # Ensure we have at least MIN_KEYFRAMES
    if len(keyframe_id_set) < MIN_KEYFRAMES:
        # Use evenly spaced frames
        step = max(1, total_frames // max_frame)
        keyframe_id_set = set(range(0, total_frames, step))
    
    # Limit to maximum keyframes and ensure minimum
    keyframe_id_set = sorted(list(keyframe_id_set))
    
    # Ensure we have at least MIN_KEYFRAMES
    if len(keyframe_id_set) < MIN_KEYFRAMES:
        # Add more frames if needed
        additional_needed = MIN_KEYFRAMES - len(keyframe_id_set)
        step = total_frames // (len(keyframe_id_set) + additional_needed + 1)
        for j in range(additional_needed):
            new_frame_id = (j + 1) * step
            if new_frame_id < total_frames and new_frame_id not in keyframe_id_set:
                keyframe_id_set.append(new_frame_id)
        keyframe_id_set = sorted(keyframe_id_set)
    
    # Limit to max_frame
    keyframe_id_set = keyframe_id_set[:max_frame]

    video = cv2.VideoCapture(video_path)
    keyframes = []
    success, frame = video.read()
    idx = 0

    while success and len(keyframes) < len(keyframe_id_set):
        if idx in keyframe_id_set:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            pil_image = pil_image.resize((448, 336))
            keyframes.append(pil_image)

        idx = idx + 1
        success, frame = video.read()

    video.release()
    
    # Final check - ensure we have at least MIN_KEYFRAMES
    if len(keyframes) < MIN_KEYFRAMES:
        print(f"⚠️ Only extracted {len(keyframes)} keyframes, below minimum of {MIN_KEYFRAMES}")
    
    print(f"✅ {len(keyframes)} keyframes extracted (target: {MIN_KEYFRAMES}-{max_frame}).")
    return keyframes

class GPT4VADDescriber:
    """SmolVLM2 video describer using GPT4VAD method (Prompt + AD Guidelines only)."""

    def __init__(self):
        print("📦 Loading SmolVLM2 model for GPT4VAD processing...")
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

    def generate_description(self, video_path: str, max_frames: int = MAX_KEYFRAMES):
        """
        Generate description using GPT4VAD method (Prompt + AD Guidelines only).
        
        Args:
            video_path (str): Path to the video file
            max_frames (int): Maximum frames for keyframe extraction (3-5 range)
        """
        try:
            # Ensure we're within our target range
            max_frames = min(max_frames, MAX_KEYFRAMES)
            max_frames = max(max_frames, MIN_KEYFRAMES)
            
            print(f"\n🎬 Generating GPT4VAD description for: {Path(video_path).name}")
            print(f"🎞️ Target keyframes: {MIN_KEYFRAMES}-{max_frames}")
            
            keyframes = extract_keyframes(video_path, max_frames)
            
            if not keyframes:
                return None

            # AD Guidelines (exactly as in main-4.py GPT4VAD method)
            ad_instructions = """Instructions:
Instruction #1. Avoid over-describing — Do not include non-essential visual details.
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
Instruction #22. If it is children's content, tailor language and pace for children's TV, considering audience feedback
Instruction #23. Do not alter, filter, or exclude content. You should describe what you see. Try to seek simplicity and succinctness in your description.
Instruction #24. Prioritize what is relevant when describing action as to not affect user experience.
Instruction #25. Include location, time, and weather conditions when relevant to the scene or plot.
Instruction #26. Focus on key content for learning and enjoyment when creating audio descriptions. This is so that the intention of the program is conveyed.
Instruction #27. When describing an instructional video/content, describe the sequence of activities first.
Instruction #28. For a dramatic production, include elements such as style, setting, focus, period, dress, facial features, objects, and aesthetics.
Instruction #29. Describe what is most essential for the viewer to know in order to follow, understand, and appreciate the intended learning outcomes of the video/content.
Instruction #30. The description should describe characters, locations, on-screen action, and on-screen information.
Instruction #31. Describe only what a sighted viewer can see.
Instruction #32. Describe main and key supporting characters' visual aspects relevant to identity and personality. Prioritize factual descriptions of traits like hair, skin, eyes, build, height, age, and visible disabilities. Ensure consistency and avoid singling out characters for specific traits. Use person-first language.
Instruction #33. If unable to confirm or if not established in the plot, do not guess or assume racial, ethnic or gender identity.
Instruction #34. When naming characters for the first time, aim to include a descriptor before the name (e.g., "a bearded man, Jack").
Instruction #35. Description should convey facial expressions, body language and reactions.
Instruction #36. When important to the meaning / intent of content, describe race using currently-accepted terminology.
Instruction #37. Avoid identifying characters solely by gender expression unless it offers unique insights not apparent otherwise to low vision viewers.
Instruction #38. Describe character clothing if it enhances characterization, plot, setting, or genre enjoyment.
Instruction #39. If text on the screen is central to understanding, establish a pattern of on-screen words being read. This may include making an announcement, such as "Words appear".
Instruction #40. In the case of subtitles, the describer should read the translation after stating that a subtitle appears.
Instruction #41. When shot changes are critical to the understanding of the scene, indicate them by describing where the action is or where characters are present in the new shot.
Instruction #42. Provide description before the content rather than after."""

            # GPT4VAD System Prompt (exactly as in main-4.py)
            system_prompt = f"""Imagine your role is to generate descriptions for videos to make them accessible to blind and low vision individuals. You will watch a sequence of keyframes from a video. Based on these keyframes, craft a description. You must follow all the given instructions. You should avoid any prefatory language, such as 'the video shows'. Output your result as a dictionary format: {{"Video_Category": A string representing the category of video you believe it to be, "Revised_Desc": A string of description.}}

{ad_instructions}"""

            # Conversation setup
            conversation = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [{"type": "image"} for _ in keyframes]
                }
            ]

            # Apply chat template and process inputs
            prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = self.processor(text=prompt, images=keyframes, return_tensors="pt").to(DEVICE)

            print(f"🚀 Starting GPT4VAD generation on CPU with {len(keyframes)} keyframes...")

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

            # Try to parse as JSON (like GPT4VAD expects)
            try:
                result_dict = json.loads(description)
                return result_dict
            except json.JSONDecodeError:
                # If not valid JSON, return as plain text
                return {"Video_Category": "Unknown", "Revised_Desc": description}

        except Exception as e:
            print(f"⚠️ Error processing {video_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def save_checkpoint(self, results_dict: Dict, checkpoint_file: str, processed_count: int):
        """Save checkpoint with current results."""
        try:
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(results_dict, f, indent=2, ensure_ascii=False)
            print(f"💾 Checkpoint saved: {processed_count} videos processed -> {checkpoint_file}")
        except Exception as e:
            print(f"⚠️ Error saving checkpoint: {e}")

    def load_checkpoint(self, checkpoint_file: str) -> Dict[str, Any]:
        """Load existing checkpoint if available."""
        if Path(checkpoint_file).exists():
            try:
                with open(checkpoint_file, 'r', encoding='utf-8') as f:
                    checkpoint_data = json.load(f)
                print(f"🔄 Checkpoint loaded: {checkpoint_file}")
                return checkpoint_data
            except Exception as e:
                print(f"⚠️ Error loading checkpoint: {e}")
        return None

    def process_videos_from_csv(self, csv_file: str, video_folder: str, output_file: str = None, max_frames: int = MAX_KEYFRAMES) -> Dict[str, Any]:
        """Process multiple videos specified in CSV file with checkpoint support."""
        
        if not Path(csv_file).exists():
            print(f"❌ CSV file not found: {csv_file}")
            return {}

        try:
            # Read CSV file
            df = pd.read_csv(csv_file)
            print(f"📊 Loaded CSV file with {len(df)} entries")
            print(f"📋 CSV columns: {list(df.columns)}")
            
            # Try to identify the video filename column
            video_col = None
            possible_cols = ['video_name', 'filename', 'video_file', 'video', 'name', 'file']
            
            for col in possible_cols:
                if col in df.columns:
                    video_col = col
                    break
            
            if video_col is None:
                # Use the first column as video filename
                video_col = df.columns[0]
                print(f"⚠️ No standard video column found, using '{video_col}' as video filename column")
            else:
                print(f"✅ Using '{video_col}' as video filename column")

        except Exception as e:
            print(f"❌ Error reading CSV file: {e}")
            return {}

        # Setup checkpoint file
        if not output_file:
            output_file = f"gpt4vad_batch_results_{max_frames}frames_{int(time.time())}.json"
        
        checkpoint_file = output_file.replace('.json', '_checkpoint.json')
        
        # Try to load existing checkpoint
        all_results = self.load_checkpoint(checkpoint_file)
        
        if all_results is None:
            # Initialize results
            all_results = {
                "processing_info": {
                    "csv_file": str(csv_file),
                    "video_folder": str(video_folder),
                    "total_videos": len(df),
                    "method": "GPT4VAD (Prompt + AD Guidelines)",
                    "max_keyframes": max_frames,
                    "min_keyframes": MIN_KEYFRAMES,
                    "checkpoint_interval": CHECKPOINT_INTERVAL,
                    "processed_videos": 0,
                    "failed_videos": 0,
                    "start_time": time.strftime("%Y-%m-%d %H:%M:%S")
                },
                "results": {}
            }
        else:
            print(f"🔄 Resuming from checkpoint: {all_results['processing_info']['processed_videos']} videos already processed")

        print(f"\n{'='*80}")
        print(f"🎥 BATCH PROCESSING: {len(df)} videos")
        print(f"📋 Method: GPT4VAD (Prompt + AD Guidelines)")
        print(f"🎞️ Keyframes per video: {MIN_KEYFRAMES}-{max_frames}")
        print(f"💾 Checkpoint every: {CHECKPOINT_INTERVAL} videos")
        print(f"📁 Video folder: {video_folder}")
        print(f"{'='*80}")

        # Process each video
        for idx, row in df.iterrows():
            video_name = str(row[video_col]).strip()
            video_id = Path(video_name).stem
            
            # Skip if already processed (checkpoint resume)
            if video_id in all_results["results"]:
                print(f"⏭️ Skipping {video_name} - already processed")
                continue
            
            # Handle different file extensions
            video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
            video_path = None
            
            # Check if video_name already has extension
            if any(video_name.lower().endswith(ext) for ext in video_extensions):
                potential_path = Path(video_folder) / video_name
                if potential_path.exists():
                    video_path = str(potential_path)
            else:
                # Try different extensions
                for ext in video_extensions:
                    potential_path = Path(video_folder) / f"{video_name}{ext}"
                    if potential_path.exists():
                        video_path = str(potential_path)
                        break

            if not video_path:
                print(f"❌ Video not found: {video_name} (skipping)")
                all_results["processing_info"]["failed_videos"] += 1
                continue

            print(f"\n{'='*60}")
            print(f"🎬 Processing {idx+1}/{len(df)}: {Path(video_path).name}")
            print(f"{'='*60}")

            try:
                # Generate description
                start_time = time.time()
                description_result = self.generate_description(video_path, max_frames)
                processing_time = time.time() - start_time

                if description_result:
                    video_results = {
                        "video_path": video_path,
                        "video_name": Path(video_path).name,
                        "video_id": video_id,
                        "status": "success",
                        "processing_time": f"{processing_time:.2f} seconds",
                        "keyframes_used": f"{MIN_KEYFRAMES}-{max_frames}",
                        "csv_row_index": idx
                    }
                    
                    if isinstance(description_result, dict):
                        video_results["generated_description"] = description_result.get("Revised_Desc", "")
                        video_results["video_category"] = description_result.get("Video_Category", "Unknown")
                    else:
                        video_results["generated_description"] = str(description_result)
                        video_results["video_category"] = "Unknown"
                    
                    all_results["results"][video_id] = video_results
                    all_results["processing_info"]["processed_videos"] += 1
                    
                    print(f"✅ Success! Generated in {processing_time:.2f} seconds")
                    print(f"📄 Category: {video_results['video_category']}")
                    print(f"📄 Preview: {video_results['generated_description'][:150]}...")
                    
                else:
                    print(f"❌ Failed to generate description for {video_name}")
                    all_results["processing_info"]["failed_videos"] += 1

                # Save checkpoint every CHECKPOINT_INTERVAL videos
                if all_results["processing_info"]["processed_videos"] % CHECKPOINT_INTERVAL == 0:
                    self.save_checkpoint(all_results, checkpoint_file, all_results["processing_info"]["processed_videos"])

            except Exception as e:
                print(f"❌ Error processing {video_name}: {str(e)}")
                all_results["processing_info"]["failed_videos"] += 1
                continue

        # Finalize results
        all_results["processing_info"]["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        
        # Save final results
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            print(f"\n💾 Final results saved to: {output_file}")
            
            # Remove checkpoint file after successful completion
            if Path(checkpoint_file).exists():
                os.remove(checkpoint_file)
                print(f"🗑️ Checkpoint file removed: {checkpoint_file}")
                
        except Exception as e:
            print(f"⚠️ Error saving final results: {e}")

        # Print summary
        print(f"\n{'='*80}")
        print("📊 BATCH PROCESSING SUMMARY:")
        print(f"{'='*80}")
        print(f"📁 Total videos in CSV: {all_results['processing_info']['total_videos']}")
        print(f"✅ Successfully processed: {all_results['processing_info']['processed_videos']}")
        print(f"❌ Failed: {all_results['processing_info']['failed_videos']}")
        print(f"🎞️ Keyframes per video: {MIN_KEYFRAMES}-{max_frames}")
        print(f"💾 Final results: {output_file}")

        return all_results

def main():
    parser = argparse.ArgumentParser(
        description="SmolVLM2 GPT4VAD Video Description Generator with CSV Support and Checkpoints (3-5 Keyframes)"
    )
    parser.add_argument("--csv_file", type=str, help="Path to CSV file containing video list")
    parser.add_argument("--video_folder", type=str, help="Path to folder containing video files")
    parser.add_argument("--single_video", type=str, help="Path to single video file (alternative to CSV)")
    parser.add_argument("--output", type=str, default=None, help="Optional path for the output JSON file")
    parser.add_argument("--max_frames", type=int, default=MAX_KEYFRAMES, help=f"Maximum keyframes to extract (default: {MAX_KEYFRAMES}, range: {MIN_KEYFRAMES}-{MAX_KEYFRAMES})")

    args = parser.parse_args()

    # Ensure max_frames is within our range
    if args.max_frames > MAX_KEYFRAMES:
        print(f"⚠️ Requested {args.max_frames} frames, limiting to {MAX_KEYFRAMES} frames maximum")
        args.max_frames = MAX_KEYFRAMES
    elif args.max_frames < MIN_KEYFRAMES:
        print(f"⚠️ Requested {args.max_frames} frames, increasing to {MIN_KEYFRAMES} frames minimum")
        args.max_frames = MIN_KEYFRAMES

    print(f"🎞️ Configuration: {MIN_KEYFRAMES}-{args.max_frames} keyframes per video")
    print(f"💾 Checkpoint interval: Every {CHECKPOINT_INTERVAL} videos")

    # Check arguments
    if args.csv_file and args.video_folder:
        # Batch processing mode
        if not Path(args.csv_file).exists():
            print(f"❌ CSV file not found: {args.csv_file}")
            return
        
        if not Path(args.video_folder).exists():
            print(f"❌ Video folder not found: {args.video_folder}")
            return

        try:
            describer = GPT4VADDescriber()
            results = describer.process_videos_from_csv(args.csv_file, args.video_folder, args.output, args.max_frames)
            
            if results.get("processing_info", {}).get("processed_videos", 0) > 0:
                print("\n🎉 Batch processing complete!")
            else:
                print("❌ No videos were successfully processed")

        except Exception as e:
            print(f"❌ An unexpected error occurred: {e}")
            import traceback
            traceback.print_exc()

    elif args.single_video:
        # Single video processing mode
        if not Path(args.single_video).exists():
            print(f"❌ Video file not found: {args.single_video}")
            return

        if not args.output:
            video_name = Path(args.single_video).stem
            args.output = f"{video_name}_gpt4vad_{args.max_frames}frames_description.json"

        try:
            describer = GPT4VADDescriber()
            
            # Process single video
            results = {
                "video_path": str(args.single_video),
                "video_name": Path(args.single_video).name,
                "method": "GPT4VAD (Prompt + AD Guidelines)",
                "keyframes_range": f"{MIN_KEYFRAMES}-{args.max_frames}",
                "generated_description": None,
                "video_category": None,
                "status": "failed",
                "processing_time": None
            }

            start_time = time.time()
            description_result = describer.generate_description(args.single_video, args.max_frames)
            processing_time = time.time() - start_time

            results["processing_time"] = f"{processing_time:.2f} seconds"

            if description_result:
                if isinstance(description_result, dict):
                    results["generated_description"] = description_result.get("Revised_Desc", "")
                    results["video_category"] = description_result.get("Video_Category", "Unknown")
                else:
                    results["generated_description"] = str(description_result)
                    results["video_category"] = "Unknown"
                
                results["status"] = "success"

            # Save results
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            if results["status"] == "success":
                print(f"\n🎉 Single video processing complete!")
                print(f"📁 Results saved to: {args.output}")
                print(f"🎞️ Used {MIN_KEYFRAMES}-{args.max_frames} keyframes")
                print(f"\n📝 RESULTS:")
                print(f"🔸 VIDEO CATEGORY: {results['video_category']}")
                print(f"🔸 GENERATED DESCRIPTION:")
                print(f"{results['generated_description']}")
            else:
                print("❌ Failed to generate description")

        except Exception as e:
            print(f"❌ An unexpected error occurred: {e}")
            import traceback
            traceback.print_exc()

    else:
        print("❌ Please provide either:")
        print("  1. --csv_file and --video_folder for batch processing")
        print("  2. --single_video for single video processing")
        print(f"\n🎞️ Keyframes: {MIN_KEYFRAMES}-{MAX_KEYFRAMES} per video")
        print(f"💾 Checkpoints: Every {CHECKPOINT_INTERVAL} videos")
        print("\nExamples:")
        print("  python GPT4VAD.py --csv_file videos.csv --video_folder /path/to/videos")
        print("  python GPT4VAD.py --single_video /path/to/video.mp4")
        print("  python GPT4VAD.py --csv_file appended.csv --video_folder test_videos --max_frames 4")

if __name__ == "__main__":
    main()