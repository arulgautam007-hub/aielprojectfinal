import torch
import segmentation_models_pytorch as smp

def create_unet_model(device="cuda"):
    """
    Creates and returns a U-Net semantic segmentation model using SMP.
    """
    print("Building U-Net Model...")
    
    # --- U-Net Architecture Initialization ---
    # The SMP library handles building the Encoder, Decoder, and Skip Connections for us.
    model = smp.Unet(
        
        # --- ENCODER ---
        # The encoder is the "contracting path" of the U-Net.
        # We use a ResNet34 architecture. It takes the image and applies convolutions 
        # to extract hierarchical features (edges, textures, and eventually complex patterns like water bodies).
        # As it goes deeper, the spatial dimensions (height/width) shrink, but the feature channels increase.
        encoder_name="resnet34",        
        
        # We initialize the ResNet34 encoder with weights pre-trained on the ImageNet dataset.
        # Transfer learning gives the model a massive head-start, as it already knows how to detect basic visual features.
        encoder_weights="imagenet",     
        
        # --- INPUT ---
        # Number of channels in our input images (3 for RGB satellite images).
        in_channels=3,                  
        
        # --- SEGMENTATION OUTPUT ---
        # Number of output channels. Since we are doing binary segmentation (Water vs Non-Water),
        # we only need 1 output class. The decoder will project the features back into a 
        # single probability map matching the original image size.
        classes=1,                      
    )
    
    # Move the model to the requested hardware device (GPU or CPU)
    model.to(device)
    
    return model

if __name__ == "__main__":
    # Test the model creation and perform a dummy forward pass
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    unet_model = create_unet_model(device=DEVICE)
    
    # Create a dummy batch representing 1 RGB image of size 256x256
    # Shape: (Batch_Size, Channels, Height, Width) -> (1, 3, 256, 256)
    dummy_input = torch.randn(1, 3, 256, 256).to(DEVICE)
    
    # Pass the image through the model
    # The input flows through the Encoder -> Skip Connections -> Decoder
    output = unet_model(dummy_input)
    
    print(f"Input shape:  {dummy_input.shape}")
    
    # The output should have the exact same spatial dimensions as the input, 
    # but with 1 channel representing the water prediction mask.
    print(f"Output shape: {output.shape} (Batch, Class, Height, Width)")
