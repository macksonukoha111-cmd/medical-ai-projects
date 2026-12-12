import torch
import torch.nn as nn
import torch.optim as optim


torch.manual_seed(42)


# --------------------------------
# 1. Create a synthetic 3D dataset
# --------------------------------

number_of_volumes = 40

channels = 1
height = 32
width = 32
depth = 16

# Low-intensity background volumes
volumes = torch.rand(
    number_of_volumes,
    channels,
    height,
    width,
    depth
) * 0.2

labels = torch.zeros(
    number_of_volumes,
    dtype=torch.long
)

# Add a bright 3D cube to half of the volumes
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
# 2. Shuffle and split the dataset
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
        features = torch.flatten(features, start_dim=1)
        output = self.classifier(features)
        return output


model = Simple3DCNN()

print("\n3D CNN:")
print(model)

print("\nNumber of trainable parameters:")
print(
    sum(
        parameter.numel()
        for parameter in model.parameters()
    )
)


# --------------------------------
# 4. Define loss and optimizer
# --------------------------------

loss_function = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------
# 5. Train the 3D CNN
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
# 6. Evaluate the model
# --------------------------------

model.eval()

with torch.no_grad():
    testing_predictions = model(
        testing_volumes
    )

    testing_classes = torch.argmax(
        testing_predictions,
        dim=1
    )

    testing_accuracy = (
        testing_classes == testing_labels
    ).float().mean()


print("\nActual testing labels:")
print(testing_labels)

print("\nPredicted testing labels:")
print(testing_classes)

print("\nFinal testing accuracy:")
print(f"{testing_accuracy.item():.2%}")