import numpy as np
import nibabel as nib 
import torch
from pathlib import Path
import matplotlib.pyplot as plt

np.random.seed(42)

volume_shape = (64, 64, 32)

synthetic_volume = np.random.normal(
    loc=100,
    scale=20,
    size=volume_shape
).astype(np.float32)

synthetic_volume[24:40, 24:40, 10:22] += 80

print("Original NumPy volume shape:")
print(synthetic_volume.shape)

print("Original data type:")
print(synthetic_volume.dtype)

affine_matrix = np.eye(4)

nifti_image = nib.Nifti1Image(
    synthetic_volume,
    affine_matrix
)

nifti_path = Path(
    "day64_synthetic_brain.nii.gz"
)


nib.save(
    nifti_image,
    nifti_path
)

loaded_image = nib.load(nifti_path)

loaded_volume = loaded_image.get_fdata(
    dtype=np.float32
)

print("\nLoaded volume shape:")
print(loaded_volume.shape)

print("\nLoaded volume data type:")
print(loaded_volume.dtype)

print("\nVoxel dimensions:")
print(loaded_image.header.get_zooms())

print("\nAffine matrix:")
print(loaded_image.affine)

print("\nMinimum voxel value:")
print(loaded_volume.min())

print("\nMaximum voxel value:")
print(loaded_volume.max())

print("\nMean voxel value:")
print(loaded_volume.mean())

volume_mean = loaded_volume.mean()
volume_standard_deviation = loaded_volume.std()

normalized_volume = (
    loaded_volume - volume_mean
) / volume_standard_deviation

print("\nNormalized volume mean:")
print(normalized_volume.mean())

print("\nNormalized volume standard deviation:")
print(normalized_volume.std())

volume_tensor = torch.from_numpy(
    normalized_volume
).float()

print("\nPyTorch tensor shape:")
print(volume_tensor.shape)

print("\nPyTorch tensor data type:")
print(volume_tensor.dtype)

volume_tensor_with_channel = volume_tensor.unsqueeze(0)

print("\nTensor shape after adding channel dimension:")
print(volume_tensor_with_channel.shape)

volume_tensor_with_batch = volume_tensor_with_channel.unsqueeze(0)

print("\nFinal 5D tensor shape:")
print(volume_tensor_with_batch.shape)

print("\nFinal tensor format:")
print("[batch, channels, depth, height, width]")

middle_slice = loaded_volume[
    :,
    :,
    loaded_volume.shape[2] // 2
]

plt.imshow(
    middle_slice,
    cmap="gray"
)

plt.title("Middle Slice of Synthetic NIfTI Volume")
plt.xlabel("Width")
plt.ylabel("Height")
plt.colorbar(label="Voxel Intensity")

plt.savefig(
    "day64_middle_slice.png"
)

plt.show()

print("\nSaved image:")
print("day64_middle_slice.png")