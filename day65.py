import torch
import matplotlib.pyplot as plt
from pathlib import Path
from monai.transforms import (
    Compose,
    LoadImage,
    EnsureChannelFirst,
    Resize,
    ScaleIntensity,
    EnsureType
)

# Load the file created by day64.py
image_path = Path(__file__).parent / "day64_synthetic_brain.nii.gz"

# Create a simple MONAI transform pipeline
pipeline = Compose(
    [
        LoadImage(
            image_only=True
        ),
        EnsureChannelFirst(
            channel_dim="no_channel"
        ),
        Resize(
            spatial_size=(64, 64, 32)
        ),
        ScaleIntensity(),
        EnsureType(
            data_type="tensor",
            dtype=torch.float32
        )
    ]
)

# Process the NIfTI file
processed_image = pipeline(image_path)

print("Processed image type:")
print(type(processed_image))

print("\nProcessed image shape:")
print(processed_image.shape)

print("\nProcessed image data type:")
print(processed_image.dtype)

print("\nMinimum intensity:")
print(processed_image.min().item())

print("\nMaximum intensity:")
print(processed_image.max().item())

# Add batch dimension
batch_image = processed_image.unsqueeze(0)

print("\nFinal batch tensor shape:")
print(batch_image.shape)

print("\nFinal tensor format:")
print("[batch, channels, height, width, depth]")

# Display the middle slice
middle_slice_index = processed_image.shape[-1] // 2

middle_slice = processed_image[
    0,
    :,
    :,
    middle_slice_index
]

plt.figure(figsize=(6, 6))

plt.imshow(
    middle_slice,
    cmap="gray"
)

plt.title("MONAI-Processed NIfTI Slice")
plt.xlabel("Width")
plt.ylabel("Height")
plt.colorbar(label="Normalized Intensity")

plt.tight_layout()

plt.savefig(
    "day65_monai_processed_slice.png"
)

plt.show()

print("\nSaved image:")
print("day65_monai_processed_slice.png")