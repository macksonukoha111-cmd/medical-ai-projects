from pathlib import Path

import matplotlib.pyplot as plt
import torch

from monai.data import Dataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    RandFlipd,
    RandGaussianNoised,
    RandRotated,
    Resized,
    ScaleIntensityd,
)


# --------------------------------
# 1. Locate the NIfTI file
# --------------------------------

project_folder = Path(__file__).parent

image_path = (
    project_folder /
    "day64_synthetic_brain.nii.gz"
)

if not image_path.exists():
    raise FileNotFoundError(
        f"Could not find:\n{image_path}\n\n"
        "Run day64.py first."
    )

print("Input file:")
print(image_path)


# --------------------------------
# 2. Define the MONAI transforms
# --------------------------------

transforms = Compose(
    [
        LoadImaged(
            keys=["image"]
        ),

        EnsureChannelFirstd(
            keys=["image"],
            channel_dim="no_channel"
        ),

        Resized(
            keys=["image"],
            spatial_size=(64, 64, 32)
        ),

        ScaleIntensityd(
            keys=["image"]
        ),

        # Randomly flip the volume horizontally
        RandFlipd(
            keys=["image"],
            spatial_axis=0,
            prob=1.0
        ),

        # Randomly rotate the volume by 90 degrees
        RandRotated(
            keys=["image"],
            range_x=1.5708,
            prob=1.0,
            mode="bilinear"
        ),

        # Add a small amount of Gaussian noise
        RandGaussianNoised(
            keys=["image"],
            prob=1.0,
            mean=0.0,
            std=0.02
        ),

        EnsureTyped(
            keys=["image"],
            dtype=torch.float32
        )
    ]
)


# --------------------------------
# 3. Create the MONAI dataset
# --------------------------------

data = [
    {
        "image": str(image_path)
    }
]

dataset = Dataset(
    data=data,
    transform=transforms
)

augmented_data = dataset[0]

augmented_image = augmented_data["image"]

print("\nAugmented image type:")
print(type(augmented_image))

print("\nAugmented image shape:")
print(augmented_image.shape)

print("\nAugmented image data type:")
print(augmented_image.dtype)

print("\nAugmented minimum intensity:")
print(augmented_image.min().item())

print("\nAugmented maximum intensity:")
print(augmented_image.max().item())


# --------------------------------
# 4. Add batch dimension
# --------------------------------

batch_image = augmented_image.unsqueeze(0)

print("\nFinal batch tensor shape:")
print(batch_image.shape)

print("\nTensor format:")
print("[batch, channels, height, width, depth]")


# --------------------------------
# 5. Display an augmented slice
# --------------------------------

middle_slice_index = augmented_image.shape[-1] // 2

augmented_slice = augmented_image[
    0,
    :,
    :,
    middle_slice_index
]

plt.figure(figsize=(6, 6))

plt.imshow(
    augmented_slice.detach().cpu().numpy(),
    cmap="gray"
)

plt.title("Augmented MONAI NIfTI Slice")
plt.xlabel("Width")
plt.ylabel("Height")
plt.colorbar(label="Intensity")

plt.tight_layout()

output_path = (
    project_folder /
    "day67_augmented_nifti_slice.png"
)

plt.savefig(
    output_path,
    dpi=150
)

plt.show()

print("\nSaved image:")
print(output_path)