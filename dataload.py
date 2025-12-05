import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from pathlib import Path
from neuralnetwork import ImgClassifiation


def run():
    #Device
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

    #Folder & File paths
    root = Path.cwd().parent
    src = Path.joinpath(root, "machine_learning_project", "src")
    fruits = Path.joinpath(root, "machine_learning_project", "data", "fruits-360_64x64")
    test_path = Path.joinpath(fruits, "Test")
    training_path = Path.joinpath(fruits, "Training")
    validation_path = Path.joinpath(fruits, "Validation")
    model_save_path = Path.joinpath(src, "model_weights.pth")


    #Transformations
    #Container holding all the transformations desired
    img_transform = transforms.Compose([
        #Resize images
        #transforms.Resize(size=(64,64)),
        #Turn image into tensor
        transforms.ToTensor()
    ])


    #Datasets
    training = ImageFolder(root=training_path, transform=img_transform)
    test = ImageFolder(root=test_path, transform=img_transform)
    validation = ImageFolder(root=validation_path, transform=img_transform)


    #Hyperparameters
    learning_rate = 12e-3
    batch_size = 96
    epochs = 5


    #Dataloaders
    training_dataloader = DataLoader(dataset=training, batch_size=batch_size, num_workers=10, shuffle=True)
    test_dataloader = DataLoader(dataset=test, batch_size=batch_size, num_workers=10, shuffle=False)
    validation_dataloader = DataLoader(dataset=validation, batch_size=batch_size, num_workers=10, shuffle=False)


    #Model, loss, optimizer
    model = ImgClassifiation().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)


    def train_loop(dataloader, model, loss_fn, optimizer):
        size = len(dataloader.dataset)
        #Set the model to training mode
        model.train()
        for batch, (X, y) in enumerate(dataloader):
            #Calculate prediction and loss
            pred = model(X)
            loss = loss_fn(pred, y)

            #Backpropagation
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if batch % 100 == 0:
                loss, current = loss.item(), batch * batch_size + len(X)
                print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


    def test_loop(dataloader, model, loss_fn):
        # Set the model to evaluation mode
        model.eval()
        size = len(dataloader.dataset)
        num_batches = len(dataloader)
        test_loss, correct = 0, 0

        with torch.no_grad():
            for X, y in dataloader:
                pred = model(X)
                test_loss += loss_fn(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        test_loss /= num_batches
        correct /= size
        print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

    #Check if there already is a model to load and improve
    if Path(model_save_path).exists():
        model.load_state_dict(torch.load(model_save_path, weights_only=True))
        model.eval()

    #Rerun the training & test loop while adjusting learning rate. (Find a better way to do this)
    def rerun(iterations:int, min_lr:float, optimizer):
        for iteration in range(iterations):
            print(f"Iteration #{iteration+1}")
            for t in range(epochs):
                print(f"Epoch {t+1}\n-------------------------------")
                train_loop(training_dataloader, model, loss_fn, optimizer)
                test_loop(test_dataloader, model, loss_fn)
        
        #Ensure that learning rate does not go too low
        if learning_rate < min_lr:
            optimizer = torch.optim.SGD(model.parameters(), lr=min_lr)
        else:
            #Reduce learning rate for next iteration
            reduced_learning_rate = learning_rate / 2
            optimizer = torch.optim.SGD(model.parameters(), lr=reduced_learning_rate)
        torch.save(model.state_dict(), model_save_path)         

    rerun(2, 1e-2, optimizer)

if __name__ == "__main__":
    run()