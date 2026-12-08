from torchvision import datasets


class MNISTDataset:
    def __init__(self, root="./data"):
        self.train_data = datasets.MNIST(root=root, train=True, download=True)
        self.test_data = datasets.MNIST(root=root, train=False, download=True)

    def get_data_flattened(self):
        X_train = self.train_data.data.float() / 255.0
        y_train = self.train_data.targets

        X_test = self.test_data.data.float() / 255.0
        y_test = self.test_data.targets

        X_train = X_train.reshape(-1, 784)
        X_test = X_test.reshape(-1, 784)

        return X_train, y_train, X_test, y_test

    def get_data(self):
        X_train = self.train_data.data.float() / 255.0
        y_train = self.train_data.targets

        X_test = self.test_data.data.float() / 255.0
        y_test = self.test_data.targets
        
        X_train = X_train.unsqueeze(1) #Adds a new dimention at index 1
        X_test =  X_test.unsqueeze(1)

        return X_train, y_train, X_test, y_test
