import os
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Import our modular model creation function
from model import create_unet_model

def get_preprocessing():
    """
    Constructs the preprocessing pipeline for inference.
    This must match the validation transforms from training EXACTLY.
    """
    return A.Compose([
        A.Resize(height=256, width=256),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
        ToTensorV2()
    ])

def predict_and_save(image_path, model, device, output_dir="outputs", threshold=0.5):
    """
    Runs inference on an unseen image and saves the binary mask and an overlay.
    """
    print(f"\nProcessing: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"❌ Error: Image {image_path} not found!")
        return

    # --- 1. Load and Prepare Image ---
    # Read with OpenCV (BGR by default) and convert to RGB
    original_img = cv2.imread(image_path)
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    # Store original dimensions so we can resize the prediction back to normal size later
    original_height, original_width = original_img_rgb.shape[:2]

    # --- 2. Preprocess Image ---
    preprocess = get_preprocessing()
    augmented = preprocess(image=original_img_rgb)
    input_tensor = augmented['image']
    
    # PyTorch expects a batch dimension. Convert (C, H, W) -> (1, C, H, W)
    input_tensor = input_tensor.unsqueeze(0).to(device)

    # --- 3. Model Inference ---
    model.eval() # Ensure dropout and batch norm are in evaluation mode
    with torch.no_grad(): # Disable gradient tracking to save memory/speed
        
        # Get raw predictions (logits)
        logits = model(input_tensor)
        
        # Apply Sigmoid to convert logits into probabilities (0.0 to 1.0)
        probs = torch.sigmoid(logits)
        
        # --- 4. Convert to Binary Mask ---
        # Any probability > threshold becomes 1 (water), else 0 (land)
        binary_mask = (probs > threshold).float()
        
        # Strip batch & channel dimensions: (1, 1, 256, 256) -> (256, 256)
        binary_mask_np = binary_mask.squeeze().cpu().numpy()

    # --- 5. Post-Process (Resize & Overlay) ---
    # Convert 0/1 binary format to 0/255 for standard image saving
    mask_visual = (binary_mask_np * 255).astype(np.uint8)
    
    # Resize the 256x256 prediction back to the original satellite image size
    mask_resized = cv2.resize(mask_visual, (original_width, original_height), interpolation=cv2.INTER_NEAREST)

    # Create a nice visual overlay (Water = Blue tint)
    overlay = original_img_rgb.copy()
    overlay[mask_resized == 255] = [0, 150, 255] # Apply blue color where water is predicted
    
    # Blend original image and the blue overlay
    alpha = 0.5 # Transparency of the overlay
    blended_img = cv2.addWeighted(overlay, alpha, original_img_rgb, 1 - alpha, 0)
    
    # --- 6. Save Outputs ---
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)
    
    mask_save_path = os.path.join(output_dir, f"{name}_mask.png")
    overlay_save_path = os.path.join(output_dir, f"{name}_overlay.jpg")
    
    # Convert RGB blended image back to BGR before saving with OpenCV
    cv2.imwrite(mask_save_path, mask_resized)
    cv2.imwrite(overlay_save_path, cv2.cvtColor(blended_img, cv2.COLOR_RGB2BGR))
    
    print(f"✅ Success! Saved outputs to '{output_dir}/'")
    print(f"   -> Mask:    {mask_save_path}")
    print(f"   -> Overlay: {overlay_save_path}")


def main():
    print("--- Running U-Net Inference Pipeline ---")
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    MODEL_WEIGHTS = "models/water_segmentation_model.pth"
    
    # Define an example test image path
    # Change this variable to point to the image you want to predict!
    TEST_IMAGE = "dataset/val/images/water_body_1.jpg" 
    
    # Initialize the model structure
    model = create_unet_model(device=DEVICE)
    
    # Load the trained weights
    if os.path.exists(MODEL_WEIGHTS):
        print(f"\nLoading weights from: {MODEL_WEIGHTS}")
        model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    else:
        print(f"\n⚠️ WARNING: Weights file '{MODEL_WEIGHTS}' not found.")
        print("Using an UNTRAINED model (predictions will look like static noise).")
        print("Train the model first using 'python train.py'.")
        
    if not os.path.exists(TEST_IMAGE):
        print(f"\n[INFO] Please place a test image at '{TEST_IMAGE}' to run inference.")
        return

    # Run the pipeline
    predict_and_save(TEST_IMAGE, model, DEVICE, output_dir="outputs")

if __name__ == "__main__":
    main()
