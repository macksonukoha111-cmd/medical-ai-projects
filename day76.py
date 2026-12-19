import torch
import torch.nn as nn
import matplotlib.pyplot as plt


torch.manual_seed(42)


# --------------------------------
# 1. Create multiple 3D volumes
# --------------------------------

number_of_volumes = 24

channels = 1
height = 32
width = 32
depth = 16

volumes = torch.rand(
    number_of_volumes,
    channels,
    height,
    width,
    depth
) * 0.2

masks = torch.zeros(
    number_of_volumes,
    channels,
    height,
    width,
    depth
)

# Create cubes in different locations
for index in range(number_of_volumes):

    start_row = 4 + (index * 3) % 16
    start_column = 4 + (index * 5) % 16
    start_depth = 2 + (index * 2) % 6

    end_row = start_row + 8
    end_column = start_column + 8
    end_depth = start_depth + 6

    volumes[
        index,
        0,
        start_row:end_row,
        start_column:end_column,
        start_depth:end_depth
    ] = 1.0

    masks[
        index,
        0,
        start_row:end_row,
        start_column:end_column,
        start_depth:end_depth
    ] = 1.0


print("All volumes shape:")
print(volumes.shape)

print("\nAll masks shape:")
print(masks.shape)

print("\nTotal foreground voxels:")
print(int(masks.sum().item()))


# --------------------------------
# 2. Split into training and validation
# --------------------------------

training_volumes = volumes[:18]
training_masks = masks[:18]

validation_volumes = volumes[18:]
validation_masks = masks[18:]

print("\nTraining volumes shape:")
print(training_volumes.shape)

print("\nTraining masks shape:")
print(training_masks.shape)

print("\nValidation volumes shape:")
print(validation_volumes.shape)

print("\nValidation masks shape:")
print(validation_masks.shape)


# --------------------------------
# 3. Define the 3D U-Net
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

        return self.output_layer(
            decoded_features
        )


model = Small3DUNet()


# --------------------------------
# 4. Define Dice functions
# --------------------------------
def calculate_dice(predicted_mask, target_mask):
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

def calculate_iou(predicted_mask, target_mask):
    smooth = 1e-6

    predicted_flat = predicted_mask.reshape(-1)
    target_flat = target_mask.reshape(-1)

    intersection = (
        predicted_flat * target_flat
    ).sum()

    union = (
        predicted_flat
        + target_flat
        - predicted_flat * target_flat
    ).sum()

    return (
        intersection + smooth
    ) / (
        union + smooth
    )


def calculate_dice_loss(logits, target_mask):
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


loss_function = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------
# 5. Train and validate
# --------------------------------

number_of_epochs = 80
training_loss_history = []
validation_loss_history = []
validation_dice_history = []

for epoch in range(number_of_epochs):

    model.train()

    training_logits = model(
        training_volumes
    )

    training_bce = loss_function(
        training_logits,
        training_masks
    )

    training_dice_loss = calculate_dice_loss(
        training_logits,
        training_masks
    )

    training_loss = (
        training_bce
        + training_dice_loss
    )

    optimizer.zero_grad()

    training_loss.backward()

    optimizer.step()

    # Validation does not update model weights
    model.eval()

    with torch.no_grad():
        validation_logits = model(
            validation_volumes
        )

        validation_bce = loss_function(
            validation_logits,
            validation_masks
        )

        validation_dice_loss = calculate_dice_loss(
            validation_logits,
            validation_masks
        )

        validation_loss = (
            validation_bce
            + validation_dice_loss
        )

        validation_probabilities = torch.sigmoid(
            validation_logits
        )

        validation_predictions = (
            validation_probabilities > 0.5
        ).float()

        validation_dice = calculate_dice(
            validation_predictions,
            validation_masks
        )

    training_loss_history.append(
        training_loss.item()
    )

    validation_loss_history.append(
        validation_loss.item()
    )

    validation_dice_history.append(
        validation_dice.item()
        )

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1:03d} | "
            f"Training loss: {training_loss.item():.4f} | "
            f"Validation loss: {validation_loss.item():.4f} | "
            f"Validation Dice: {validation_dice.item():.4f}"
        )


# --------------------------------
# 6. Final validation evaluation
# --------------------------------

model.eval()

with torch.no_grad():
    final_logits = model(
        validation_volumes
    )

    final_probabilities = torch.sigmoid(
        final_logits
    )

    final_predictions = (
        final_probabilities > 0.5
    ).float()

final_iou = calculate_iou(
    final_predictions,
    validation_masks
)

true_positive_voxels = (
    final_predictions * validation_masks
).sum()

true_negative_voxels = (
    (1 - final_predictions)
    * (1 - validation_masks)
).sum()

false_positive_voxels = (
    final_predictions
    * (1 - validation_masks)
).sum()

false_negative_voxels = (
    (1 - final_predictions)
    * validation_masks
).sum()

voxel_precision = (
    true_positive_voxels
    / (
        true_positive_voxels
        + false_positive_voxels
        + 1e-6
    )
)

voxel_recall = (
    true_positive_voxels
    / (
        true_positive_voxels
        + false_negative_voxels
        + 1e-6
    )
)

print("\nFinal IoU score:")
print(f"{final_iou.item():.4f}")

print("\nVoxel precision:")
print(f"{voxel_precision.item():.4f}")

print("\nVoxel recall:")
print(f"{voxel_recall.item():.4f}")

print("\nTrue-positive voxels:")
print(int(true_positive_voxels.item()))

print("\nTrue-negative voxels:")
print(int(true_negative_voxels.item()))

print("\nFalse-positive voxels:")
print(int(false_positive_voxels.item()))

print("\nFalse-negative voxels:")
print(int(false_negative_voxels.item()))

print("\nValidation predicted mask shape:")
print(final_predictions.shape)

print("\nValidation target mask shape:")
print(validation_masks.shape)


# --------------------------------
# 7. Display one validation result
# --------------------------------

volume_index = 0

# Find a depth slice containing foreground voxels
foreground_per_slice = validation_masks[
    volume_index,
    0
].sum(dim=(0, 1))

slice_index = torch.argmax(
    foreground_per_slice
).item()

print("\nDisplayed validation slice:")
print(slice_index)

input_slice = validation_volumes[
    volume_index,
    0,
    :,
    :,
    slice_index
]

target_slice = validation_masks[
    volume_index,
    0,
    :,
    :,
    slice_index
]

prediction_slice = final_predictions[
    volume_index,
    0,
    :,
    :,
    slice_index
]

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)

plt.imshow(
    input_slice.detach().numpy(),
    cmap="gray",
    vmin=0,
    vmax=1
)

plt.title("Validation Volume")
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
    prediction_slice.detach().numpy(),
    cmap="Reds",
    alpha=0.45,
    vmin=0,
    vmax=1
)

plt.title("Predicted Mask Overlay")
plt.axis("off")

plt.tight_layout()

output_file = "day76_validation_segmentation.png"
plt.savefig(
    output_file,
    dpi=150
)

plt.close()

print("\nSaved image:")
print(output_file)

epochs = range(
    1,
    number_of_epochs + 1
)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)

plt.plot(
    epochs,
    training_loss_history,
    label="Training loss"
)

plt.plot(
    epochs,
    validation_loss_history,
    label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)

plt.plot(
    epochs,
    validation_dice_history,
    color="green",
    label="Validation Dice"
)

plt.xlabel("Epoch")
plt.ylabel("Dice score")
plt.title("Validation Dice Score")
plt.legend()
plt.grid(True)

plt.tight_layout()

history_file = "day76_training_history.png"

plt.savefig(
    history_file,
    dpi=150
)

plt.show()

print("\nSaved training history graph:")
print(history_file)
