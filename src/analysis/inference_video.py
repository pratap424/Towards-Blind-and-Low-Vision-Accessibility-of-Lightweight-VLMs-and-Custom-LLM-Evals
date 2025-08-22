import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

def main():
    """
    SmolVLM2-2.2B Video Inference Script
    
    This script demonstrates how to use the SmolVLM2-2.2B model for video description.
    It's optimized for both CPU and GPU inference with proper attention implementation.
    """
    
    # Model configuration
    model_dir = "/home/dl/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-2.2B-Instruct/snapshots/482adb537c021c86670beed01cd58990d01e72e4"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    attn_impl = "flash_attention_2" if device == "cuda" else "eager"
    
    print(f"🔧 Device: {device} | Attention: {attn_impl}")

    # Load processor and model
    print("📦 Loading processor...")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    
    print("📦 Loading model...")
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        _attn_implementation=attn_impl
    )
    
    # Explicitly move model to GPU when using Flash Attention 2.0
    if device == "cuda":
        model = model.to(device)
        print("✅ Model moved to GPU")

    # Prepare input messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "path": "/home/dl/Downloads/smol_inference/a.mp4"},
                {"type": "text", "text": "Describe this video in detail."}
            ],
        }
    ]

    print("🎬 Processing video...")
    
    # Process inputs
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        video_load_backend="decord"  # Use Decord to avoid PyAV errors
    ).to(device, dtype=torch.bfloat16)

    print("🚀 Generating description...")
    
    # Generate description
    generated_ids = model.generate(**inputs, do_sample=False, max_new_tokens=64)
    outputs = processor.batch_decode(generated_ids, skip_special_tokens=True)

    print("✅ Video Description:", outputs[0])

def inference_with_custom_prompt(video_path: str, custom_prompt: str = "Describe this video in detail."):
    """
    Custom inference function with configurable prompt
    
    Args:
        video_path (str): Path to the video file
        custom_prompt (str): Custom prompt for video description
    """
    
    model_dir = "/home/dl/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-2.2B-Instruct/snapshots/482adb537c021c86670beed01cd58990d01e72e4"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    attn_impl = "flash_attention_2" if device == "cuda" else "eager"
    
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        _attn_implementation=attn_impl
    )
    
    if device == "cuda":
        model = model.to(device)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "path": video_path},
                {"type": "text", "text": custom_prompt}
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        video_load_backend="decord"
    ).to(device, dtype=torch.bfloat16)

    generated_ids = model.generate(**inputs, do_sample=False, max_new_tokens=128)
    outputs = processor.batch_decode(generated_ids, skip_special_tokens=True)

    return outputs[0]

if __name__ == "__main__":
    main()