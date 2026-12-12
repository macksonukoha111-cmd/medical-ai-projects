from pathlib import Path

import torch
import torch.nn as nn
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


torch.manual_seed(42)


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
# 2. Create the MONAI pipeline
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
# 3. Create the dataset and loader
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

data_loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)

batch = next(iter(data_loader))

image_batch = batch["image"]

print("\nInput batch shape:")
print(image_batch.shape)

print("\nInput batch format:")
print("[batch, channels, height, width, depth]")


# --------------------------------
# 4. Define a 3D CNN
# --------------------------------

class Simple3DCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv3d(
                in_channels=1,
                out_channels=4,
                kernel_size=3
            ),
            nn.ReLU(),
            nn.MaxPool3d(
                kernel_size=2,
                stride=2
            )
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                in_features=4 * 31 * 31 * 15,
                out_features=2
            )
        )

    def forward(self, image):
        features = self.features(image)
        output = self.classifier(features)
        return output


model = Simple3DCNN()

print("\n3D CNN:")
print(model)


# --------------------------------
# 5. Run a forward pass
# --------------------------------

model.eval()

with torch.no_grad():
    feature_maps = model.features(image_batch)
    predictions = model(image_batch)

print("\nFeature maps shape:")
print(feature_maps.shape)

print("\nPrediction shape:")
print(predictions.shape)

print("\nRaw prediction values:")
print(predictions)


# --------------------------------
# 6. Inspect the predicted class
# --------------------------------

predicted_class = torch.argmax(
    predictions,
    dim=1
)

print("\nPredicted class:")
print(predicted_class)

print("\nNumber of trainable parameters:")
print(
    sum(
        parameter.numel()
        for parameter in model.parameters()
    )
)