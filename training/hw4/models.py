"""Four history encoders sharing the HW3 context/gate/classifier design."""
import torch
from torch import nn


class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
                                    nn.Conv1d(16, 32, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return self.layers(x.unsqueeze(1)).mean(dim=2)


class GRUEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True)

    def forward(self, x):
        _, hidden = self.gru(x.unsqueeze(-1))
        return hidden[-1]


class PositionCNNEncoder(nn.Module):
    def __init__(self, dilated=False):
        super().__init__()
        if dilated:
            # Three kernel-5 layers with dilation 1/2/4: receptive field 29.
            self.layers = nn.Sequential(
                nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
                nn.Conv1d(16, 32, 5, padding=4, dilation=2), nn.ReLU(),
                nn.Conv1d(32, 32, 5, padding=8, dilation=4), nn.ReLU())
        else:
            # Same convolutions as the original CNN: change only the readout.
            self.layers = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
                                        nn.Conv1d(16, 32, 3, padding=1), nn.ReLU())
        # Four ordered temporal bins preserve coarse position within the window.
        self.readout = nn.Sequential(nn.AdaptiveAvgPool1d(4), nn.Flatten(),
                                     nn.Linear(128, 32), nn.ReLU())

    def forward(self, x):
        return self.readout(self.layers(x.unsqueeze(1)))


class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(1, 32)
        self.position = nn.Parameter(torch.empty(1, 40, 32))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(32, 2, dim_feedforward=64,
                    dropout=0.1, batch_first=True, activation="relu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, x):
        # All tokens are observed history. No future samples or decoder are used.
        tokens = self.embedding(x.unsqueeze(-1)) + self.position
        return self.encoder(tokens).mean(dim=1)


class ActivationClassifier(nn.Module):
    def __init__(self, name):
        super().__init__()
        encoders = {"mlp": lambda: nn.Sequential(nn.Linear(40, 32), nn.ReLU()),
                    "cnn": CNNEncoder, "gru": GRUEncoder, "transformer": TransformerEncoder,
                    "cnn_position": PositionCNNEncoder,
                    "cnn_dilated_position": lambda: PositionCNNEncoder(dilated=True)}
        self.signal = encoders[name]()
        self.context = nn.Sequential(nn.Linear(4, 32), nn.ReLU())
        self.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
        self.gate = nn.Linear(64, 32)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        s, c = self.signal(x[:, :40]), self.context(x[:, 40:])
        if self.training:
            c = c * (torch.rand((x.shape[0], 1), device=x.device) >= 0.5).to(x.dtype) * 2
        g = torch.sigmoid(self.gate(torch.cat([s, c], dim=1)))
        return self.classifier(torch.cat([2*g*s, 2*(1-g)*c], dim=1))
