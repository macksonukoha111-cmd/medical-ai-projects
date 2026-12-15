import torch
import torch.nn as nn
import matplotlib.pyplot as plt


torch.manual_seed(42)


# --------------------------------
# 1. Create synthetic volume and mask
# --------------------------------

volume = torch.rand(
    1,
    1,
    32,
    32,
    16
) * 0.2

target_mask = torch.zeros(
    1,
    1,
    32,
    32,
    16
)

# Add a bright 3D target region
volume[
    0,
    0,
    12:20,
    12:20,
    5:11
] = 1.0

target_mask[
    0,
    0,
    12:20,
    12:20,
    5:11
] = 1.0

print("Volume shape:")
print(volume.shape)

print("\nTarget mask shape:")
print(target_mask.shape)

print("\nTarget foreground voxels:")
print(int(target_mask.sum().item()))


# --------------------------------
# 2. Define the 3D U-Net
# --------------------------------

class Small3DUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder1 = nn.Sequential(
            nn.Conv3d(
                in_channels=1,
                out_channels=4,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv3d(
                in_channels=4,
                out_channels=4,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU()
        )

        self.pool = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )

        self.encoder2 = nn.Sequential(
            nn.Conv3d(
                in_channels=4,
                out_channels=8,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv3d(
                in_channels=8,
                out_channels=8,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU()
        )

        self.up = nn.ConvTranspose3d(
            in_channels=8,
            out_channels=4,
            kernel_size=2,
            stride=2
        )

        self.decoder = nn.Sequential(
            nn.Conv3d(
                in_channels=8,
                out_channels=4,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv3d(
                in_channels=4,
                out_channels=4,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU()
        )

        self.output_layer = nn.Conv3d(
            in_channels=4,
            out_channels=1,
            kernel_size=1
        )

    def forward(self, volume):
        encoder_features = self.encoder1(volume)

        pooled_features = self.pool(
            encoder_features
        )

        bottleneck_features = self.encoder2(
            pooled_features
        )

        upsampled_features = self.up(
            bottleneck_features
        )

        combined_features = torch.cat(
            [
                upsampled_features,
                encoder_features
            ],
            dim=1
        )

        decoded_features = self.decoder(
            combined_features
        )

        segmentation_logits = self.output_layer(
            decoded_features
        )

        return segmentation_logits


model = Small3DUNet()


# --------------------------------
# 3. Define Dice score and loss
# --------------------------------

def dice_score(predicted_mask, target_mask):
    smooth = 1e-6

    predicted_flat = predicted_mask.reshape(-1)
    target_flat = target_mask.reshape(-1)

    intersection = (
        predicted_flat * target_flat
    ).sum()

    dice = (
        2 * intersection + smooth
    ) / (
        predicted_flat.sum()
        + target_flat.sum()
        + smooth
    )

    return dice


def dice_loss(logits, target_mask):
    probabilities = torch.sigmoid(logits)

    smooth = 1e-6

    intersection = (
        probabilities * target_mask
    ).sum()

    dice = (
        2 * intersection + smooth
    ) / (
        probabilities.sum()
        + target_mask.sum()
        + smooth
    )

    return 1 - dice


binary_cross_entropy = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------
# 4. Train the 3D U-Net
# --------------------------------

number_of_epochs = 100

for epoch in range(number_of_epochs):

    model.train()

    logits = model(volume)

    bce_loss = binary_cross_entropy(
        logits,
        target_mask
    )

    segmentation_loss = dice_loss(
        logits,
        target_mask
    )

    total_loss = bce_loss + segmentation_loss

    optimizer.zero_grad()

    total_loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:
        model.eval()

        with torch.no_grad():
            probabilities = torch.sigmoid(
                model(volume)
            )

            predicted_mask = (
                probabilities > 0.5
            ).float()

            dice = dice_score(
                predicted_mask,
                target_mask
            )

        print(
            f"Epoch {epoch + 1:03d} | "
            f"BCE loss: {bce_loss.item():.4f} | "
            f"Dice loss: {segmentation_loss.item():.4f} | "
            f"Dice score: {dice.item():.4f}"
        )


# --------------------------------
# 5. Evaluate the trained model
# --------------------------------

model.eval()

with torch.no_grad():
    final_logits = model(volume)

    final_probabilities = torch.sigmoid(
        final_logits
    )

    final_predicted_mask = (
        final_probabilities > 0.5
    ).float()

final_dice = dice_score(
    final_predicted_mask,
    target_mask
)

intersection = (
    final_predicted_mask * target_mask
).sum()

false_positive_voxels = (
    final_predicted_mask * (1 - target_mask)
).sum()

false_negative_voxels = (
    (1 - final_predicted_mask) * target_mask
).sum()

print("\nFinal predicted mask shape:")
print(final_predicted_mask.shape)

print("\nFinal probability range:")
print(
    final_probabilities.min().item(),
    final_probabilities.max().item()
)

print("\nPredicted foreground voxels:")
print(int(final_predicted_mask.sum().item()))

print("\nTarget foreground voxels:")
print(int(target_mask.sum().item()))

print("\nOverlapping foreground voxels:")
print(int(intersection.item()))

print("\nFalse-positive voxels:")
print(int(false_positive_voxels.item()))

print("\nFalse-negative voxels:")
print(int(false_negative_voxels.item()))

print("\nFinal Dice score:")
print(f"{final_dice.item():.4f}")


# --------------------------------
# 6. Display the result
# --------------------------------

middle_slice_index = 8

input_slice = volume[
    0,
    0,
    :,
    :,
    middle_slice_index
]

target_slice = target_mask[
    0,
    0,
    :,
    :,
    middle_slice_index
]

predicted_slice = final_predicted_mask[
    0,
    0,
    :,
    :,
    middle_slice_index
]

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(
    input_slice.detach().numpy(),
    cmap="gray",
    vmin=0,
    vmax=1
)
plt.title("Input Volume")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(
    target_slice.detach().numpy(),
    cmap="gray",
    vmin=0,
    vmax=1
)
plt.title("Target Mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(
    input_slice.detach().numpy(),
    cmap="gray",
    vmin=0,
    vmax=1
)
plt.imshow(
    predicted_slice.detach().numpy(),
    cmap="Reds",
    alpha=0.45,
    vmin=0,
    vmax=1
)
plt.title("Predicted Mask Overlay")
plt.axis("off")

plt.tight_layout()

output_file = "day73_trained_segmentation.png"

plt.savefig(
    output_file,
    dpi=150
)

plt.show()

print("\nSaved image:")
print(output_file)