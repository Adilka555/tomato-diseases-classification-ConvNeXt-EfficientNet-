"""Train the EfficientNet-B0 classification head and save the weights.

The convolutional body stays frozen at its ImageNet weights. Only the new
linear layer, 1280 -> number of leaf classes, is updated.

Expects this layout next to the script:

    data/train/<class>/*.jpg
    data/valid/<class>/*.jpg

Run from the project root:

    python train_efficientnet.py

Weights land in checkpoints/. The best validation accuracy and the last
epoch are stored separately.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_loaders(data_dir: Path, batch_size: int):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    train_ds = ImageFolder(data_dir / "train", transform=transform)
    valid_ds = ImageFolder(data_dir / "valid", transform=transform)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False, num_workers=2
    )
    return train_ds, train_loader, valid_loader


def build_model(num_classes: int):
    # ImageNet weights stay in the convolutions. The old 1000-way layer is replaced.
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total


def save_checkpoint(path: Path, model, classes, epoch: int, valid_acc: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": list(classes),
            "epoch": epoch,
            "valid_acc": valid_acc,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}")

    train_ds, train_loader, valid_loader = build_loaders(args.data, args.batch_size)
    model = build_model(len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
    )

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        valid_acc = accuracy(model, valid_loader, device)
        train_loss = running_loss / seen
        print(f"epoch {epoch}  train loss {train_loss:.3f}  valid acc {valid_acc:.3f}")

        save_checkpoint(
            args.out / "efficientnet_b0_last.pt",
            model,
            train_ds.classes,
            epoch,
            valid_acc,
        )
        if valid_acc > best_acc:
            best_acc = valid_acc
            save_checkpoint(
                args.out / "efficientnet_b0_best.pt",
                model,
                train_ds.classes,
                epoch,
                valid_acc,
            )
            print(f"saved best checkpoint  valid acc {valid_acc:.3f}")

    print(f"best valid acc {best_acc:.3f}")
    print(f"weights: {args.out.resolve()}")


if __name__ == "__main__":
    main()
