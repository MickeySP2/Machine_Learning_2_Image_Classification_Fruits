from torch import nn

class ImgClassifiation(nn.Module):
    #Convolutional neural network for image processing / classification
    def __init__(self):
        super().__init__()

        self.conv_stack = nn.Sequential(
            #Convolutional layers 
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        #Linear layer for labeling
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 226),
        )

    def forward(self, x):
        x = self.conv_stack(x)
        x = self.classifier(x)
        return x
    

if __name__ == "__main__":
    pass