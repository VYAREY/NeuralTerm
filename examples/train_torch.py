"""Train a small CPU classifier on generated data. Requires PyTorch."""
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from neuralterm import ui


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=["terminal", "graphics"], default="terminal")
    args = parser.parse_args()
    torch.manual_seed(7)
    features = torch.randn(4096, 8)
    labels = (features[:, 0] * features[:, 1] + features[:, 2] > 0).long()
    loader = DataLoader(TensorDataset(features, labels), batch_size=64, shuffle=True)
    model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.CrossEntropyLoss()
    epochs = 10
    model.train()
    with ui.dashboard(epochs=epochs, batches=len(loader), renderer=args.renderer,
                      name="MLP / binary classification", batch_style="led_matrix") as run:
        for _ in range(epochs):
            for x, y in loader:
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                accuracy = (logits.detach().argmax(dim=1) == y).float().mean()
                run.update(loss=loss.item(), accuracy=accuracy.item())


if __name__ == "__main__":
    main()
