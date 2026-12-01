import torch 
import torch.nn as nn 

def _make_activation(activation: str) -> nn.Module:
  name = activation.lower()
  if name == "relu":
    return nn.ReLU()
  if name == "gelu":
    return nn.GELU()
  raise ValueError(
      f"Unsupported activation '{activation}'. Expected 'relu' or 'gelu'."
  )

class MLPmulticlass(nn.Module):
    """FFNN for multi class classification"""

    def __init__(self, input_features: int, hidden_dim: tuple [int,...], output_features: int = 7, activation: str = "relu", dropout: float= 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_features

        # hidden layers
        for h_layer in hidden_dim:
            layers.append(nn.Linear(prev_dim, h_layer))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_layer

    
        # output layer
        layers.append(nn.Linear(prev_dim, output_features))
        self.net = nn.Sequential(*layers)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Smoke test
if __name__ == "__main__":
    model = MLPmulticlass(
        input_features=54,
        hidden_dim=(128,32),
        output_features=7,
        activation="relu"
    )
    dummy_x = torch.randn(12,54)
    output = model(dummy_x)
    print("Input shape:",dummy_x.shape)
    print("Output shape", output.shape)
