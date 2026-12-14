import torch
import torch.nn as nn


torch.manual_seed(42)


# --------------------------------
# 1. Create a synthetic 3D volume
# --------------------------------

volume = torch.rand(
    1,
    1,
    32,
    32,
    16
)

# Format:
# [batch, channels, height, width, depth]

print("Input volume shape:")
print(volume.shape)


# --------------------------------
# 2. Define a small 3D U-Net
# --------------------------------

class Small3DUNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder block 1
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

        # Downsampling
        self.pool = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )

        # Encoder block 2 / bottleneck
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

        # Upsampling
        self.up = nn.ConvTranspose3d(
            in_channels=8,
            out_channels=4,
            kernel_size=2,
            stride=2
        )

        # Decoder block
        # Input channels are:
        # 4 upsampled channels + 4 skip-connection channels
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

        # Final segmentation layer
        self.output_layer = nn.Conv3d(
            in_channels=4,
            out_channels=1,
            kernel_size=1
        )

    def forward(self, volume):
        # Encoder
        encoder_features = self.encoder1(volume)

        print("\nEncoder feature shape:")
        print(encoder_features.shape)

        # Downsample
        pooled_features = self.pool(
            encoder_features
        )

        print("\nPooled feature shape:")
        print(pooled_features.shape)

        # Bottleneck
        bottleneck_features = self.encoder2(
            pooled_features
        )

        print("\nBottleneck feature shape:")
        print(bottleneck_features.shape)

        # Upsample
        upsampled_features = self.up(
            bottleneck_features
        )

        print("\nUpsampled feature shape:")
        print(upsampled_features.shape)

        # Skip connection
        combined_features = torch.cat(
            [
                upsampled_features,
                encoder_features
            ],
            dim=1
        )

        print("\nCombined feature shape:")
        print(combined_features.shape)

        # Decoder
        decoded_features = self.decoder(
            combined_features
        )

        print("\nDecoded feature shape:")
        print(decoded_features.shape)

        # Produce one output value per voxel
        segmentation_logits = self.output_layer(
            decoded_features
        )

        return segmentation_logits


# --------------------------------
# 3. Run the U-Net
# --------------------------------

model = Small3DUNet()

print("\n3D U-Net:")
print(model)

model.eval()

with torch.no_grad():
    segmentation_logits = model(volume)

print("\nSegmentation logits shape:")
print(segmentation_logits.shape)

print("\nNumber of trainable parameters:")
print(
    sum(
        parameter.numel()
        for parameter in model.parameters()
    )
)


# --------------------------------
# 4. Convert logits to probabilities
# --------------------------------

segmentation_probabilities = torch.sigmoid(
    segmentation_logits
)

print("\nSegmentation probability shape:")
print(segmentation_probabilities.shape)

print("\nMinimum probability:")
print(segmentation_probabilities.min().item())

print("\nMaximum probability:")
print(segmentation_probabilities.max().item())


# --------------------------------
# 5. Create a binary prediction mask
# --------------------------------

predicted_mask = (
    segmentation_probabilities > 0.5
).float()

print("\nPredicted mask shape:")
print(predicted_mask.shape)

print("\nUnique predicted mask values:")
print(torch.unique(predicted_mask))