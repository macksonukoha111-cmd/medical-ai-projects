from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from monai.data import Dataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Resized,
    ScaleIntensityd,
)


# --------------------------------
# 1. Find the NIfTI file
# --------------------------------

project_folder = Path(__file__).parent

image_path = project_folder / "day64_synthetic_brain.nii.gz"

if not image_path.exists():
    raise FileNotFoundError(
        f"Could not find the input file:\n{image_path}\n\n"
        "Run day64.py first so it creates the NIfTI file."
    )

print("Input file:")
print(image_path)


# --------------------------------
# 2. Create the MONAI data list
# --------------------------------

data = [
    {
        "image": str(image_path)
    }
]


# --------------------------------
# 3. Create the transform pipeline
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

        EnsureTyped(
            keys=["image"],
            dtype=torch.float32
        )
    ]
)


# --------------------------------
# 4. Create a MONAI Dataset
# --------------------------------

dataset = Dataset(
    data=data,
    transform=transforms
)

print("\nNumber of dataset records:")
print(len(dataset))


# --------------------------------
# 5. Create a DataLoader
# --------------------------------

data_loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)


# --------------------------------
# 6. Read one batch
# --------------------------------

batch = next(iter(data_loader))

batch_image = batch["image"]

print("\nBatch type:")
print(type(batch_image))

print("\nBatch tensor shape:")
print(batch_image.shape)

print("\nBatch data type:")
print(batch_image.dtype)

print("\nMinimum intensity:")
print(batch_image.min().item())

print("\nMaximum intensity:")
print(batch_image.max().item())


# --------------------------------
# 7. Display multiple slices
# --------------------------------

# Batch format:
# [batch, channels, height, width, depth]

middle_slice = batch_image[
    0, 0, :, :, 16
]

slice_before_middle = batch_image[
    0, 0, :, :, 10
]

slice_after_middle = batch_image[
    0, 0, :, :, 22
]

slices = [
    slice_before_middle,
    middle_slice,
    slice_after_middle
]

slice_titles = [
    "Slice 10",
    "Slice 16",
    "Slice 22"
]

plt.figure(figsize=(12, 4))

for index, image_slice in enumerate(slices):
    plt.subplot(1, 3, index + 1)

    plt.imshow(
        image_slice.detach().cpu().numpy(),
        cmap="gray"
    )

    plt.title(slice_titles[index])
    plt.axis("off")

plt.suptitle("Multiple Slices from a MONAI NIfTI Batch")
plt.tight_layout()

output_path = project_folder / "day66_multiple_nifti_slices.png"

plt.savefig(
    output_path,
    dpi=150
)

plt.show()

print("\nSaved image:")
print(output_path)