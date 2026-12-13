
import torch
import torch.nn as nn


class TransformerChannelEstimator(nn.Module):

    def __init__(
        self,
        input_features=8,
        d_model=64,
        num_heads=4,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        # Convert input features into Transformer embedding
        self.input_projection = nn.Linear(
            input_features, d_model
        )

        # Learnable positional information
        self.positional_encoding = nn.Parameter(
            torch.randn(1, 64, d_model) * 0.02
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Reconstruct channel features
        self.output_projection = nn.Linear(
            d_model, input_features
        )

    def forward(self, x):

        # Input: (batch, 8, 64)
        # Convert to: (batch, 64, 8)
        x = x.transpose(1, 2)

        x = self.input_projection(x)

        x = x + self.positional_encoding

        x = self.transformer(x)

        x = self.output_projection(x)

        # Return: (batch, 8, 64)
        return x.transpose(1, 2)


# ============================================================
# TEST TRANSFORMER
# ============================================================

if __name__ == "__main__":

    model = TransformerChannelEstimator()

    sample_input = torch.randn(16, 8, 64)

    output = model(sample_input)

    print("TRANSFORMER MODEL TEST")
    print("------------------------------")

    print("Input shape :", sample_input.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_parameters)

    assert output.shape == sample_input.shape

    print("\nTransformer model working successfully!")
