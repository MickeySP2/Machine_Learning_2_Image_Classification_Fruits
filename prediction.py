import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path
from torchvision.datasets import ImageFolder
from neuralnetwork import ImgClassifiation 

#PATHS
root = Path.cwd().parent
model_weights = Path.joinpath(root, "machine_learning_project", "src", "model_weights.pth")
fruits = Path.joinpath(root, "machine_learning_project", "data", "fruits-360_64x64")
test_path = Path.joinpath(fruits, "Test")


#Load model used to classify images
model = ImgClassifiation()
model.load_state_dict(torch.load(model_weights, map_location="cpu"))
model.eval()

#Define transforms, by default the model is trained on RGB images of size 64x64
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

#Get folder names for prediction
test = ImageFolder(root=test_path, transform=transform)
class_names = test.classes

#Load image to be classified
img_path = "C:/Users/SPAC-O-8/Pictures/fruit1.jpg"
image = Image.open(img_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0)
test = ImageFolder(root=test_path, transform=transform)

#Predict and label input image
with torch.no_grad():
    outputs = model(input_tensor)
probabilities = torch.softmax(outputs, dim=1)[0]
pred_class = probabilities.argmax().item()

print("Prediction:", class_names[pred_class])
