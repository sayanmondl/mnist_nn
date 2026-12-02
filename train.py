import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader

from dataset import MNISTDataset
from model import DigitMLP


def evaluate(model: DigitMLP, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            preds = model.forward(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            # print(labels.size(0))
            total += labels.size(0)

    return correct / total


def main():
    X_train, y_train, X_test, y_test = MNISTDataset().get_data()
    model = DigitMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(dataset=train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=1000, shuffle=False)

    epochs = 10
    for i in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            outputs = model.forward(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader.dataset)
        test_acc = evaluate(model, test_loader)
        print(f"Epoch [{i+1}/{epochs}], Loss: {train_loss:.4f}, Acc: {test_acc:.4f}")

    model_name = "digit_rec.pt"
    torch.save(model.state_dict(), model_name)
    print(f"Model saved to {model_name}")


if __name__ == "__main__":
    main()
