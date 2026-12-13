
import torch
import torch.nn as nn


class HybridCNNTransformer(nn.Module):

    def __init__(
        self,
        input_channels=8,
        output_channels=8,
        d_model=64,
        num_heads=4,
        num_layers=2
    ):
        super().__init__()

        # CNN feature extraction
        self.cnn = nn.Sequential(

            nn.Conv1d(
                input_channels, 32,
                kernel_size=3, padding=1
            ),
            nn.ReLU(),

            nn.Conv1d(
                32, d_model,
                kernel_size=3, padding=1
            ),
            nn.ReLU()
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Learnable positional encoding
        self.positional_encoding = nn.Parameter(
            torch.randn(1, 64, d_model) * 0.02
        )

        # Channel reconstruction
        self.output_layer = nn.Linear(
            d_model, output_channels
        )

    def forward(self, x):

        # Input: (batch, 8, 64)

        # CNN extracts frequency-domain features
        x = self.cnn(x)

        # Rearrange for Transformer
        # (batch, 64, 64)
        x = x.transpose(1, 2)

        # Add positional information
        x = x + self.positional_encoding

        # Transformer learns long-range relationships
        x = self.transformer(x)
        x = self.output_layer(x)

        # Convert back to (batch, channels, subcarriers)
        x = x.transpose(1, 2)

        return x


# ============================================================
# TEST HYBRID MODEL
# ============================================================

if __name__ == "__main__":

    model = HybridCNNTransformer()

    sample_input = torch.randn(16, 8, 64)

    output = model(sample_input)

    print("HYBRID CNN-TRANSFORMER MODEL TEST")
    print("----------------------------------")

    print("Input shape :", sample_input.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_parameters)
    assert output.shape == sample_input.shape

    print("\nHybrid model working successfully!")
