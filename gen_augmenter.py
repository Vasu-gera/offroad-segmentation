
import argparse
import os
import torch
from PIL import Image
import numpy as np
import cv2
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from controlnet_aux import CannyDetector

# Import from train_segmentation for efficient mask conversion if needed, 
# but for generation we rely on visual edges of the mask
try:
    from train_segmentation import value_map, n_classes, convert_mask
except ImportError:
    pass

def make_canny_condition(image):
    # If image is a mask (integer or colored), Canny works on intensity changes
    image = np.array(image)
    
    # If it's a raw int mask (H,W), convert to visual (H,W,3) to get edges
    if len(image.shape) == 2:
        # Simple visualization for edges: multiply to spread values
        # or use mask_to_color if available. 
        # Canny needs 0-255 uint8.
        # Unique classes define edges.
        
        # Strategy: Edges exist where class ID changes.
        # We can use standard Canny on the raw index map scaled up?
        # Or better: use Canny on the colored mask.
        pass
        
    # We will use OpenCV Canny directly as ControlNet expects a canny map
    # But ControlNet pipeline usually takes an RGB image and extracts Canny itself
    # OR we pass the Canny image directly.
    
    # Let's assume input is the "Geometric Lock" - the segmentation mask itself.
    # We want to force the generator to respect these boundaries.
    
    # Pre-process mask to be a high-contrast image for Canny
    # Scale indices 0-10 to 0-255
    if len(image.shape) == 2:
        image = (image * (255 // 10)).astype(np.uint8)
        image = np.stack([image]*3, axis=-1)
        
    low_threshold = 100
    high_threshold = 200
    
    image = cv2.Canny(image, low_threshold, high_threshold)
    image = image[:, :, None]
    image = np.concatenate([image, image, image], axis=2)
    return Image.fromarray(image)

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic samples using ControlNet")
    parser.add_argument("--data_dir", type=str, required=True, help="Root dataset directory")
    parser.add_argument("--input_list", type=str, required=True, help="List of weak samples (csv/txt)")
    parser.add_argument("--output_dir", type=str, default="synthetic_hard_samples", help="Where to save outputs")
    parser.add_argument("--prompt", type=str, default="photorealistic desert landscape, heavy sandstorm, dust in the air, cinematic lighting, extreme weather, 8k", help="Prompt for generation")
    parser.add_argument("--negative_prompt", type=str, default="cartoon, anime, painting, low quality, bad anatomy, blur", help="Negative prompt")
    parser.add_argument("--strength", type=float, default=1.0, help="ControlNet strength (geometry lock)")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of variations per mask")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output struct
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
    pipe.enable_model_cpu_offload() # Saves GPU memory
    
    # Read input list
    with open(args.input_list, 'r') as f:
        # Skip header if present
        lines = f.readlines()
        if lines[0].startswith("Filename"):
            lines = lines[1:]
            
    # Process
    print(f"Generating {len(lines)} sets of synthetic images...")
    
    for line in lines:
        parts = line.strip().split(',')
        filename = parts[0]
        # Ignore scores for now, we just generate for all in list
        
        # Paths
        mask_path = os.path.join(args.data_dir, "Segmentation", filename)
        
        if not os.path.exists(mask_path):
            print(f"Mask not found: {mask_path}, skipping.")
            continue
            
        # Load Mask (The Anchor)
        mask = Image.open(mask_path)
        
        # Convert to Canny Condition
        # IMPORTANT: To lock geometry, we use the edges of the segmentation mask
        canny_image = make_canny_condition(mask)
        
        # Generate
        # We reuse the mask filename with a prefix
        base_name = os.path.splitext(filename)[0]
        
        # To conserve VRAM, maybe process one by one
        images = pipe(
            args.prompt,
            num_inference_steps=20,
            generator=torch.manual_seed(0),
            image=canny_image,
            controlnet_conditioning_scale=args.strength,
            negative_prompt=args.negative_prompt,
            num_images_per_prompt=args.num_samples
        ).images
        
        for idx, img in enumerate(images):
            new_name = f"synth_storm_{base_name}_{idx}.png"
            
            # Save Synthetic Image
            img.save(os.path.join(args.output_dir, "Color_Images", new_name))
            
            # Save Original Mask (Copy) 
            # We strictly reuse the mask because geometry is locked
            mask.save(os.path.join(args.output_dir, "Segmentation", new_name))
            
            print(f"Generated: {new_name}")

    print("Generation complete!")

if __name__ == "__main__":
    main()
