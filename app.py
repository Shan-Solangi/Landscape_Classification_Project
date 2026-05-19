import os
import torch
import torch.nn as nn
from flask import Flask, request, jsonify
from torchvision import transforms, models
from PIL import Image
import io

app = Flask(__name__)

# 1. Configuration & Label Maps
CLASS_NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
WEIGHTS_PATH = 'landscape_resnet50.pth'

# 2. Setup Device and Load Model Globally
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_trained_model():
    # Build identical architecture used in training
    model = models.resnet50()
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 6)
    
    if os.path.exists(WEIGHTS_PATH):
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
        print(f"Flask loaded model weights successfully from {WEIGHTS_PATH}")
    else:
        print(f"Warning: {WEIGHTS_PATH} not found. API running with uninitialized weights.")
        
    model = model.to(device)
    model.eval()
    return model

# Initialize the model instance
model = load_trained_model()

# 3. Image Preprocessing Transformation Pipeline
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 4. API Endpoints
@app.route('/predict', methods=['POST'])
def predict():
    # Check if an image file was uploaded in the POST request
    if 'file' not in request.files:
        return jsonify({'error': 'No file part found in the request parameters'}), 400
        
    uploaded_file = request.files['file']
    if uploaded_file.filename == '':
        return jsonify({'error': 'No file selected for upload'}), 400

    try:
        # Read file stream directly into memory without writing to disk
        img_bytes = uploaded_file.read()
        raw_image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # Apply transforms and add batch dimension
        input_tensor = transform(raw_image).unsqueeze(0).to(device)
        
        # Execute model inference prediction
        with torch.no_grad():
            outputs = model(input_tensor)
            _, predicted_idx = torch.max(outputs, 1)
            
        prediction = CLASS_NAMES[predicted_idx.item()]
        
        # Return structured JSON delivery
        return jsonify({
            'status': 'success',
            'prediction': prediction.upper()
        })

    except Exception as e:
        return jsonify({'error': f"Failed to parse or process image: {str(e)}"}), 500

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'message': 'Landscape Classification Flask API is running!',
        'endpoint': '/predict',
        'method': 'POST (requires an image file attached as \"file\")'
    })

if __name__ == '__main__':
    # Run server on port 5000, exposed globally (0.0.0.0) for easy container access later
    app.run(host='0.0.0.0', port=5000, debug=False)
