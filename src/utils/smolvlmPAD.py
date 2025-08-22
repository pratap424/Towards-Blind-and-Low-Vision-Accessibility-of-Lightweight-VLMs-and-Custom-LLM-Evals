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

if __name__ == "__main__":
    print("SmolVLM Processing Utilities")
    print("This file contains core utilities for SmolVLM2 video processing")