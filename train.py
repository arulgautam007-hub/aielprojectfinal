import os
# pyrefly: ignore [missing-import]
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from tqdm import tqdm

# Import our custom modules
from data_loader import create_data_loaders
from model import create_unet_model
from metrics import calculate_all_metrics

# --- Training Phase ---
def train_one_epoch(model, loader, optimizer, criterion, device):
    """Handles one complete pass over the training dataset."""
    model.train() 
    
    running_loss = 0.0
    # Dictionary to keep running totals of our 5 metrics
    running_metrics = {"iou": 0.0, "dice": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0}
    
    loop = tqdm(loader, desc="Training", leave=False)
    
    for images, masks in loop:
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        predictions = model(images)
        loss = criterion(predictions, masks)
        
        # Backward pass
        optimizer.zero_grad() 
        loss.backward()       
        optimizer.step()      
        
        # Calculate and accumulate metrics
        batch_metrics = calculate_all_metrics(predictions, masks)
        
        running_loss += loss.item()
        for key in running_metrics:
            running_metrics[key] += batch_metrics[key]
        
        loop.set_postfix(loss=loss.item())
        
    # Return epoch averages
    avg_loss = running_loss / len(loader)
    avg_metrics = {k: v / len(loader) for k, v in running_metrics.items()}
    return avg_loss, avg_metrics


# --- Validation Phase ---
def validate_one_epoch(model, loader, criterion, device):
    """Handles one complete pass over the validation dataset."""
    model.eval() 
    
    running_loss = 0.0
    running_metrics = {"iou": 0.0, "dice": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0}
    
    loop = tqdm(loader, desc="Validation", leave=False)
    
    with torch.no_grad():
        for images, masks in loop:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass only
            predictions = model(images)
            loss = criterion(predictions, masks)
            
            # Calculate and accumulate metrics
            batch_metrics = calculate_all_metrics(predictions, masks)
            
            running_loss += loss.item()
            for key in running_metrics:
                running_metrics[key] += batch_metrics[key]
            
    avg_loss = running_loss / len(loader)
    avg_metrics = {k: v / len(loader) for k, v in running_metrics.items()}
    return avg_loss, avg_metrics


def main():
    print("--- Starting Semantic Segmentation Training Pipeline ---")
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")
    
    EPOCHS = 20
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    MODEL_SAVE_PATH = "models/water_segmentation_model.pth"
    
    train_img_path = "dataset/train/images"
    if not os.path.exists(train_img_path):
        print(f"\n[WAIT] Dataset not found at {train_img_path}.")
        return

    print("Loading datasets...")
    train_loader, val_loader = create_data_loaders(
        train_img_dir=train_img_path,
        train_mask_dir="dataset/train/masks",
        val_img_dir="dataset/val/images",
        val_mask_dir="dataset/val/masks",
        batch_size=BATCH_SIZE
    )
    
    model = create_unet_model(device=DEVICE)
    
    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
    def criterion(preds, targets):
        return bce_loss(preds, targets) + dice_loss(preds, targets)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_loss = float('inf')
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    print("\nTraining Started!")
    for epoch in range(EPOCHS):
        print(f"\n--- Epoch [{epoch+1}/{EPOCHS}] ---")
        
        train_loss, t_met = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, v_met = validate_one_epoch(model, val_loader, criterion, DEVICE)
        
        print(f"Train => Loss: {train_loss:.4f} | IoU: {t_met['iou']:.4f} | Dice: {t_met['dice']:.4f} | Acc: {t_met['accuracy']:.4f} | Prec: {t_met['precision']:.4f} | Rec: {t_met['recall']:.4f}")
        print(f"Val   => Loss: {val_loss:.4f} | IoU: {v_met['iou']:.4f} | Dice: {v_met['dice']:.4f} | Acc: {v_met['accuracy']:.4f} | Prec: {v_met['precision']:.4f} | Rec: {v_met['recall']:.4f}")
        
        if val_loss < best_val_loss:
            print(f"✨ Validation loss improved ({best_val_loss:.4f} --> {val_loss:.4f}). Saving model checkpoint!")
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print("\n✅ Training Complete!")

if __name__ == "__main__":
    main()
