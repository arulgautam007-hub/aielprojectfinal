import torch

def calculate_all_metrics(preds, targets, threshold=0.5):
    """
    Calculates essential semantic segmentation metrics.
    
    Mathematical Fundamentals:
    Given a binary classification:
    - TP (True Positives): Model predicts water, ground truth is water.
    - TN (True Negatives): Model predicts land, ground truth is land.
    - FP (False Positives): Model predicts water, ground truth is land.
    - FN (False Negatives): Model predicts land, ground truth is water.
    """
    # 1. Convert logits to binary predictions
    probs = torch.sigmoid(preds)
    preds_binary = (probs > threshold).float()
    
    # Flatten tensors to simplify calculation. 
    # Shape becomes (Batch_size, Number_of_Pixels)
    preds_flat = preds_binary.view(preds_binary.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    
    # Calculate Base Confusion Matrix values per image in the batch
    TP = (preds_flat * targets_flat).sum(dim=1)
    FP = (preds_flat * (1 - targets_flat)).sum(dim=1)
    FN = ((1 - preds_flat) * targets_flat).sum(dim=1)
    TN = ((1 - preds_flat) * (1 - targets_flat)).sum(dim=1)
    
    # Add a small epsilon to prevent division by zero errors
    epsilon = 1e-7
    
    # --- 1. IoU (Intersection over Union) / Jaccard Index ---
    # Math: TP / (TP + FP + FN)
    # Explanation: Out of all pixels predicted as water AND actual water pixels, 
    # how many were correct? This severely punishes false positives.
    iou = (TP + epsilon) / (TP + FP + FN + epsilon)
    
    # --- 2. Dice Coefficient (F1 Score) ---
    # Math: 2*TP / (2*TP + FP + FN)
    # Explanation: Harmonic mean of precision and recall. Very similar to IoU 
    # but double weights the intersection.
    dice = (2 * TP + epsilon) / (2 * TP + FP + FN + epsilon)
    
    # --- 3. Pixel Accuracy ---
    # Math: (TP + TN) / (TP + TN + FP + FN)
    # Explanation: Overall percentage of correctly classified pixels (both water and land).
    # WARNING: Can be highly misleading if the image is 99% land. Predicting all land gives 99% accuracy!
    accuracy = (TP + TN + epsilon) / (TP + TN + FP + FN + epsilon)
    
    # --- 4. Precision ---
    # Math: TP / (TP + FP)
    # Explanation: Out of all pixels the model *predicted* as water, how many were actually water?
    # High precision means low false alarms.
    precision = (TP + epsilon) / (TP + FP + epsilon)
    
    # --- 5. Recall (Sensitivity) ---
    # Math: TP / (TP + FN)
    # Explanation: Out of all *actual* water pixels, how many did the model correctly find?
    # High recall means the model didn't miss many water bodies.
    recall = (TP + epsilon) / (TP + FN + epsilon)
    
    # Return average scores across the batch as a dictionary
    return {
        "iou": iou.mean().item(),
        "dice": dice.mean().item(),
        "accuracy": accuracy.mean().item(),
        "precision": precision.mean().item(),
        "recall": recall.mean().item()
    }
