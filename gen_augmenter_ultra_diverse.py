"""
Ultra-Diverse Synthetic Sample Generator
Generates 7 weather/lighting conditions: Sandstorm, Fog, Dusk, Rain, Night, Extreme Dust, Sunset
"""
import argparse
import os
import torch
from PIL import Image
import numpy as np
import cv2
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from tqdm import tqdm

def make_canny_condition(image):
    """Convert mask to Canny edge map for geometric locking."""
    image = np.array(image)
    
    if len(image.shape) == 2:
        # Scale indices to 0-255 for visibility
        image = (image * (255 // 10)).astype(np.uint8)
        image = np.stack([image]*3, axis=-1)
        
    low_threshold = 100
    high_threshold = 200
    
    image = cv2.Canny(image, low_threshold, high_threshold)
    image = image[:, :, None]
    image = np.concatenate([image, image, image], axis=2)
    return Image.fromarray(image)

# Ultra-diverse prompts for different conditions
PROMPTS = {
    'sandstorm': "photorealistic desert landscape, heavy sandstorm, dust in the air, low visibility, cinematic lighting, 8k",
    'fog': "photorealistic desert landscape, thick fog, misty atmosphere, low visibility, soft lighting, 8k",
    'dusk': "photorealistic desert landscape, sunset, golden hour, dramatic lighting, long shadows, 8k",
    'rain': "photorealistic desert landscape, heavy rain, wet ground, storm clouds, dramatic weather, 8k",
    'night': "photorealistic desert landscape, night time, moonlight, dark atmosphere, stars visible, 8k",
    'extreme_dust': "photorealistic desert landscape, extreme dust storm, orange sky, apocalyptic atmosphere, 8k",
    'sunset': "photorealistic desert landscape, vibrant sunset, purple and orange sky, silhouettes, 8k",
}

NEGATIVE_PROMPT = "cartoon, anime, painting, low quality, bad anatomy, blur, text, watermark"

def main():
    parser = argparse.ArgumentParser(description="Generate ultra-diverse synthetic samples")
    parser.add_argument("--data_dir", type=str, required=True, help="Root dataset directory")
    parser.add_argument("--input_list", type=str, required=True, help="List of weak samples")
    parser.add_argument("--output_dir", type=str, default="synthetic_ultra_diverse", help="Output directory")
    parser.add_argument("--samples_per_condition", type=int, default=70, help="Samples per weather condition")
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(os.path.join(args.output_dir, "Color_Images"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "Segmentation"), exist_ok=True)
    
    # Load Models
    print("Loading ControlNet (Canny)...")
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16
    )
    
    print("Loading Stable Diffusion...")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", controlnet=controlnet, torch_dtype=torch.float16
    )
    
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    
    # Read input list
    with open(args.input_list, 'r') as f:
        lines = f.readlines()
        if lines[0].startswith("Filename"):
            lines = lines[1:]
    
    # Calculate samples per condition
    total_samples = min(len(lines), args.samples_per_condition * len(PROMPTS))
    samples_per_cond = total_samples // len(PROMPTS)
    
    print(f"Generating {samples_per_cond} samples per condition ({len(PROMPTS)} conditions)")
    print(f"Total: {samples_per_cond * len(PROMPTS)} synthetic images")
    print(f"Conditions: {', '.join(PROMPTS.keys())}")
    
    sample_idx = 0
    
    for condition_name, prompt in PROMPTS.items():
        print(f"\n{'='*60}")
        print(f"Generating {condition_name.upper()} samples...")
        print(f"{'='*60}")
        
        for i in tqdm(range(samples_per_cond), desc=condition_name):
            if sample_idx >= len(lines):
                break
                
            line = lines[sample_idx].strip()
            parts = line.split(',')
            filename = parts[0]
            
            # Load mask
            mask_path = os.path.join(args.data_dir, "Segmentation", filename)
            
            if not os.path.exists(mask_path):
                print(f"Mask not found: {mask_path}, skipping.")
                sample_idx += 1
                continue
            
            mask = Image.open(mask_path)
            canny_image = make_canny_condition(mask)
            
            # Generate
            base_name = os.path.splitext(filename)[0]
            new_name = f"synth_{condition_name}_{base_name}.png"
            
            try:
                images = pipe(
                    prompt,
                    num_inference_steps=20,
                    generator=torch.manual_seed(sample_idx),
                    image=canny_image,
                    controlnet_conditioning_scale=1.0,
                    negative_prompt=NEGATIVE_PROMPT,
                    num_images_per_prompt=1
                ).images
                
                # Save
                images[0].save(os.path.join(args.output_dir, "Color_Images", new_name))
                mask.save(os.path.join(args.output_dir, "Segmentation", new_name))
                
            except Exception as e:
                print(f"Error generating {new_name}: {e}")
            
            sample_idx += 1
    
    print(f"\n{'='*60}")
    print(f"Generation complete! Created {sample_idx} synthetic samples.")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
