
import torch
import torch.nn as nn


class CNNChannelEstimator(nn.Module):

    def __init__(self, input_channels=8, output_channels=8):
        super().__init__()

        self.feature_extractor = nn.Sequential(

            # First convolution layer
            nn.Conv1d(
                in_channels=input_channels,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Second convolution layer
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Third convolution layer
            nn.Conv1d(
                in_channels=64,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Reconstruct channel coefficients
            nn.Conv1d(
                in_channels=32,
                out_channels=output_channels,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):
        return self.feature_extractor(x)


# ============================================================
# TEST THE CNN MODEL
# ============================================================

if __name__ == "__main__":

    model = CNNChannelEstimator()

    # Simulate a batch of 16 dataset samples
    sample_input = torch.randn(16, 8, 64)

    # Forward pass
    output = model(sample_input)

    print("CNN MODEL TEST")
    print("------------------------------")

    print("Input shape :", sample_input.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_parameters)

    assert output.shape == sample_input.shape

    print("\nCNN model working successfully!")
