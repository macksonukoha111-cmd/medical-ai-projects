import torch
import matplotlib.pyplot as plt


torch.manual_seed(42)


# --------------------------------
# 1. Create a synthetic 3D volume
# --------------------------------

height = 32
width = 32
depth = 16

volume = torch.rand(
    1,
    height,
    width,
    depth
) * 0.2

# Create a binary segmentation mask
mask = torch.zeros(
    1,
    height,
    width,
    depth
)


# --------------------------------
# 2. Add a synthetic target region
# --------------------------------

# The target region is a bright 3D cube
volume[
    0,
    12:20,
    12:20,
    5:11
] = 1.0

# The same region is labelled as foreground
mask[
    0,
    12:20,
    12:20,
    5:11
] = 1.0


print("Volume shape:")
print(volume.shape)

print("\nMask shape:")
print(mask.shape)

print("\nVolume data type:")
print(volume.dtype)

print("\nMask data type:")
print(mask.dtype)

print("\nUnique mask values:")
print(torch.unique(mask))

print("\nBackground voxels:")
print((mask == 0).sum().item())

print("\nForeground voxels:")
print((mask == 1).sum().item())


# --------------------------------
# 3. Add batch dimensions
# --------------------------------

# Current format:
# [channels, height, width, depth]
#
# Model format:
# [batch, channels, height, width, depth]

volume_batch = volume.unsqueeze(0)
mask_batch = mask.unsqueeze(0)

print("\nVolume batch shape:")
print(volume_batch.shape)

print("\nMask batch shape:")
print(mask_batch.shape)


# --------------------------------
# 4. Select the middle slice
# --------------------------------

middle_slice_index = depth // 2

volume_slice = volume[
    0,
    :,
    :,
    middle_slice_index
]

mask_slice = mask[
    0,
    :,
    :,
    middle_slice_index
]


# --------------------------------
# 5. Display image and mask
# --------------------------------

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)

plt.imshow(
    volume_slice.numpy(),
    cmap="gray",
    vmin=0,
    vmax=1
)

plt.title("Synthetic Volume Slice")
plt.axis("off")

plt.subplot(1, 3, 2)

plt.imshow(
    mask_slice.numpy(),
    cmap="gray",
    vmin=0,
    vmax=1
)

plt.title("Segmentation Mask")
plt.axis("off")

plt.subplot(1, 3, 3)

plt.imshow(
    volume_slice.numpy(),
    cmap="gray",
    vmin=0,
    vmax=1
)

plt.imshow(
    mask_slice.numpy(),
    cmap="Reds",
    alpha=0.45,
    vmin=0,
    vmax=1
)

plt.title("Mask Overlay")
plt.axis("off")

plt.tight_layout()

output_file = "day71_segmentation_mask.png"

plt.savefig(
    output_file,
    dpi=150
)

plt.show()

print("\nSaved image:")
print(output_file)