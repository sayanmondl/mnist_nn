### **Digit MLP and CNN over MNIST dataset**

Package installation:
---
```shell
pip install -r requirements.txt
```

Training:
---

Options:
- `-e / --epochs`: Number of epochs
- `-m / --model`: Choose between MLP and CNN ("mlp" or "cnn")

```shell
python train.py -e 5 -m cnn
```

Predicting:
---

Options:
- `-i / --image`: Image path
- `-m / --model`: Choose between MLP and CNN ("mlp" or "cnn")

```shell
python train.py -i ./raw/seven.jpeg -m cnn
```