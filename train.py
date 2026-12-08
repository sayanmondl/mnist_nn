import torch
import torch.nn as nn
import argparse

from torch.utils.data import TensorDataset, DataLoader

from dataset import MNISTDataset
from model import DigitMLP, DigitCNN


def evaluate(model: nn.Module, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


def train_model(model, X_train, y_train, X_test, y_test, epochs, model_name):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    for i in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        test_acc = evaluate(model, test_loader)

        print(
            f"Epoch [{i+1}/{epochs}], "
            f"Loss: {train_loss:.4f}, "
            f"Acc: {test_acc:.4f}"
        )

    torch.save(model.state_dict(), model_name)
    print(f"Model saved to {model_name}")


def mlp_train(epochs):
    X_train, y_train, X_test, y_test = MNISTDataset().get_data_flattened()

    model = DigitMLP()
    train_model(model, X_train, y_train, X_test, y_test, epochs, "digit_mlp.pt")


def cnn_train(epochs):
    X_train, y_train, X_test, y_test = MNISTDataset().get_data()

    model = DigitCNN()
    train_model(model, X_train, y_train, X_test, y_test, epochs, "digit_cnn.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", choices=["mlp", "cnn"], help="Choose the model architecture")
    parser.add_argument("-e", "--epochs", type=int, help="Choose the epochs", default=20)
    args = parser.parse_args()

    if args.model == "cnn":
        cnn_train(args.epochs)
    else:
        mlp_train(args.epochs)


if __name__ == "__main__":
    main()
