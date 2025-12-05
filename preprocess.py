from torchvision import  transforms
from torchvision.datasets import ImageFolder
from pathlib import Path
from PIL import Image

"""
Take test, train and validation images and apply transforms such as size reduction
and save in identical folder structure. 
"""


#Folder & File paths
root = Path.cwd().parent
data_folder = Path(root, "machine_learning_project", "data")
fruits = Path.joinpath(root, "machine_learning_project", "data", "fruits-360_original-size")
test_path = Path.joinpath(fruits, "Test")
training_path = Path.joinpath(fruits, "Training")
validation_path = Path.joinpath(fruits, "Validation")

#Transformations
#Container holding all the transformations desired
img_transform = transforms.Compose([
    #Resize images
    transforms.Resize(size=(64,64)),
    #Turn image into tensor
    transforms.ToTensor()
])

def process_images(folder_lst:list, output_dir_name:str):
    #Process the images and create folders. Source folders should contain only image files.
    
    #Create parent folder for processed images and test, training, validation folders
    output_dir = Path.joinpath(data_folder, output_dir_name)
    for folder in folder_lst:
        origin_folder = Path.joinpath(fruits, folder)
        #Create test, train val, folder structure
        subfolder = Path.joinpath(output_dir, folder)
        subfolder.mkdir(parents=True, exist_ok=True)

        
        #Create folder structure for each class
        for classification in ImageFolder(root=origin_folder).classes:
            origin_path = Path.joinpath(origin_folder, classification)
            destination_path = Path.joinpath(subfolder, classification)
            destination_path.mkdir(parents=True, exist_ok=True)


            #Check that a file is chosen (and not a folder)
            for img_name in list(origin_path.iterdir()):
                if img_name.is_file():
                    #Load image as RGB
                    img = Image.open(img_name).convert("RGB")

                    #Apply transform
                    img_tensor = img_transform(img)

                    #Convert back to PIL for saving
                    img_resized = transforms.ToPILImage()(img_tensor)

                    #Save to new folder
                    save_path = Path(destination_path, img_name.name)
                    img_resized.save(save_path)

    # For each image in folder Get Image names, resize
    # Save resized image in destination folder, repeat loop

process_images(["Test", "Training", "Validation"], "fruits-360_64x64")