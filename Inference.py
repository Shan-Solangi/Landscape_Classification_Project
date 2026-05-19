import sys
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# Static list of dataset category targets
CLASS_NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

def predict_image(image_path, weights_path='landscape_resnet50.pth'):
    # 1. Verification checks
    if not os.path.exists(image_path):
        return f"Error: Image file '{image_path}' not found."
    if not os.path.exists(weights_path):
        return f"Error: Model weights file '{weights_path}' missing. Train the model first."

    # 2. Setup Device and Architecture Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = models.resnet50()
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 6)
    
    # Load weights checkpoint
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()

    # 3. Preprocess Input Image
    transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    try:
        raw_image = Image.open(image_path).convert('RGB')
        input_tensor = transform(raw_image).unsqueeze(0).to(device)
    except Exception as e:
        return f"Error processing image file: {str(e)}"

    # 4. Model Prediction Execution
    with torch.no_grad():
        outputs = model(input_tensor)
        _, predicted_idx = torch.max(outputs, 1)
        
    return CLASS_NAMES[predicted_idx.item()]

if __name__ == '__main__':
    # Allows terminal execution: python Inference.py test.jpg
    if len(sys.argv) > 1:
        img_target = sys.argv[1]
        result = predict_image(img_target)
        print(f"Inference Result: {result.upper()}")
    else:
        print("Please provide an image path. Example: python Inference.py path_to_image.jpg")
