import argparse
from PIL import Image, ImageFilter
from skimage.filters import threshold_multiotsu
import matplotlib.pyplot as plt
from scipy import ndimage
import numpy as np

import torch

from model import DigitMLP, DigitCNN


def image_preprocessing(image_path, model) -> torch.Tensor:
    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)

    bg = np.asarray(
        img.filter(ImageFilter.GaussianBlur(max(arr.shape) / 8)),  # Applied gaussian blur
        dtype=np.float32,
    )
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])  # Find border
    if (np.median(border) > 127):  # If median > 127 backgroud is probably lighter and ink is dark
        diff = bg - arr
    else:
        diff = arr - bg

    diff = np.clip(diff, 0, None)  # Remove negative intensities
    if diff.max() < 30:
        raise ValueError("No digit found in the image.")

    diff = np.clip(diff / np.percentile(diff, 99.5) * 255, 0, 255)  # Contrast Stretching

    # Ternary thresholding
    t = threshold_multiotsu(diff, classes=3)
    levels = np.digitize(diff, t)

    strong = ndimage.binary_dilation(levels == 2, iterations=2)  # Binary dilation
    labels, n = ndimage.label(strong)

    if n == 0:
        raise ValueError("No digit found.")

    biggest = 1 + np.argmax(ndimage.sum(strong, labels, range(1, n + 1)))  # Find the biggest connected component
    keep = labels == biggest  # only keep the biggest label

    ys, xs = np.where(keep)  # Find all the True position coordinates
    y0, y1, x0, x1 = (
        ys.min(),
        ys.max() + 1,
        xs.min(),
        xs.max() + 1,
    )  # find the pixel coordinates that contains the digit

    arr = (levels * 127.5) * keep  # 2 * 127.5 = 255(white), 1 * 127.5 = 127.5(gray), 0 * 127.5 = 0(black)
    arr = arr[y0:y1, x0:x1]  # Crop to the digit

    h, w = arr.shape
    scaling_f = 20 / max(h, w)  # Scaling factor

    new_w = max(1, round(w * scaling_f))
    new_h = max(1, round(h * scaling_f))

    digit = (Image.fromarray(arr).resize((new_w, new_h), Image.LANCZOS).convert("L"))  # Resized image

    coord = (28 - digit.width) // 2, (28 - digit.height) // 2  # Coordinate of the position to paste

    canvas = Image.new(mode="L", size=(28, 28), color=0)  # 28x28 black canvas
    canvas.paste(digit, box=coord)

    plt.imshow(canvas, cmap="gray")
    plt.show()

    new_arr = np.asarray(canvas, dtype=np.float32)
    new_arr = new_arr / 255.0  # Scale to (0-1)

    if(model == "mlp"):
        tensor = torch.from_numpy(new_arr).reshape(1, 784)  # Tensor from the numpy array and flattened
    else:
        tensor = torch.from_numpy(new_arr).unsqueeze(0).unsqueeze(0) # To (1, 1, 28, 28)
        
    return tensor


def predict(image_path, model):
    digit = image_preprocessing(image_path=image_path, model=model)
    model.eval()
    with torch.no_grad():
        logits = model(digit)
        probabilities = torch.softmax(logits, dim=1)
        predicted_digit = torch.argmax(logits, dim=1).item()

        for i in range(10):
            print(
                f"Digit: {i}, "
                f"Logit: {logits[0][i].item():.4f}, "
                f"Probability: {probabilities[0][i].item():.4f}"
            )
        print("Predicted digit:", predicted_digit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--image", help="Path of the image to predict")
    parser.add_argument("-m", "--model", choices=["mlp", "cnn"], help="MLP or CNN")

    args = parser.parse_args()

    if (args.model == "cnn"):
        model = DigitCNN()
        model.load_state_dict(torch.load("digit_cnn.pt"))
    else:
        model = DigitMLP()
        model.load_state_dict(torch.load("digit_mlp.pt"))
        
    predict(image_path=args.image, model=model)


if __name__ == "__main__":
    main()
