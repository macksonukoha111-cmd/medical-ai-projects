import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


torch.manual_seed(42)


# --------------------------------
# 1. Create synthetic 3D volumes
# --------------------------------

number_of_volumes = 40

volumes = torch.rand(
    number_of_volumes,
    1,
    32,
    32,
    16
) * 0.2

labels = torch.zeros(
    number_of_volumes,
    dtype=torch.long
)

# Add bright cube to Class 1 volumes
for index in range(number_of_volumes // 2, number_of_volumes):
    volumes[
        index,
        0,
        12:20,
        12:20,
        5:11
    ] = 1.0

    labels[index] = 1


print("All volumes shape:")
print(volumes.shape)

print("\nAll labels shape:")
print(labels.shape)

print("\nClass 0 records:")
print((labels == 0).sum().item())

print("\nClass 1 records:")
print((labels == 1).sum().item())


# --------------------------------
# 2. Shuffle and split the data
# --------------------------------

shuffled_indices = torch.randperm(
    number_of_volumes
)

shuffled_volumes = volumes[
    shuffled_indices
]

shuffled_labels = labels[
    shuffled_indices
]

training_volumes = shuffled_volumes[:32]
training_labels = shuffled_labels[:32]

testing_volumes = shuffled_volumes[32:]
testing_labels = shuffled_labels[32:]


print("\nTraining volumes shape:")
print(training_volumes.shape)

print("\nTesting volumes shape:")
print(testing_volumes.shape)

print("\nTraining Class 0 records:")
print((training_labels == 0).sum().item())

print("Training Class 1 records:")
print((training_labels == 1).sum().item())

print("\nTesting Class 0 records:")
print((testing_labels == 0).sum().item())

print("Testing Class 1 records:")
print((testing_labels == 1).sum().item())


# --------------------------------
# 3. Define the 3D CNN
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
            ),

            nn.Conv3d(
                in_channels=4,
                out_channels=8,
                kernel_size=3
            ),
            nn.ReLU(),

            nn.AdaptiveAvgPool3d(
                output_size=(1, 1, 1)
            )
        )

        self.classifier = nn.Linear(
            in_features=8,
            out_features=2
        )

    def forward(self, volume):
        features = self.features(volume)
        features = torch.flatten(
            features,
            start_dim=1
        )
        return self.classifier(features)


model = Simple3DCNN()


# --------------------------------
# 4. Define loss and optimizer
# --------------------------------

loss_function = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------
# 5. Train the model
# --------------------------------

number_of_epochs = 30

for epoch in range(number_of_epochs):

    model.train()

    predictions = model(
        training_volumes
    )

    loss = loss_function(
        predictions,
        training_labels
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    predicted_classes = torch.argmax(
        predictions,
        dim=1
    )

    training_accuracy = (
        predicted_classes == training_labels
    ).float().mean()

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch {epoch + 1:02d} | "
            f"Loss: {loss.item():.4f} | "
            f"Training accuracy: "
            f"{training_accuracy.item():.2%}"
        )


# --------------------------------
# 6. Generate test predictions
# --------------------------------

model.eval()

with torch.no_grad():
    testing_predictions = model(
        testing_volumes
    )

    predicted_classes = torch.argmax(
        testing_predictions,
        dim=1
    )


# Convert tensors to NumPy arrays
actual_labels = testing_labels.numpy()
predicted_labels = predicted_classes.numpy()


# --------------------------------
# 7. Calculate classification metrics
# --------------------------------

matrix = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
)

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

true_negative = matrix[0, 0]
false_positive = matrix[0, 1]
false_negative = matrix[1, 0]
true_positive = matrix[1, 1]

sensitivity = (
    true_positive /
    (true_positive + false_negative)
    if (true_positive + false_negative) > 0
    else 0
)

specificity = (
    true_negative /
    (true_negative + false_positive)
    if (true_negative + false_positive) > 0
    else 0
)


# --------------------------------
# 8. Print results
# --------------------------------

print("\nActual testing labels:")
print(actual_labels)

print("\nPredicted testing labels:")
print(predicted_labels)

print("\nConfusion matrix:")
print(matrix)

print("\nTrue negatives:")
print(true_negative)

print("False positives:")
print(false_positive)

print("False negatives:")
print(false_negative)

print("True positives:")
print(true_positive)

print("\nAccuracy:")
print(f"{accuracy:.2%}")

print("\nSensitivity/Recall:")
print(f"{sensitivity:.2%}")

print("\nSpecificity:")
print(f"{specificity:.2%}")

print("\nClassification report:")
print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=[
            "Class 0",
            "Class 1"
        ],
        zero_division=0
    )
)