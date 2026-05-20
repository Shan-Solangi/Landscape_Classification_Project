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

# Embedded clean HTML/JavaScript UI Template for the Browser View
HTML_FRONTEND = """
<!DOCTYPE html>
<html>
<head>
    <title>Landscape Classifier</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; max-width: 500px; margin: 60px auto; padding: 20px; background-color: #f4f6f9; text-align: center; }
        .card { background: white; padding: 35px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }
        h2 { color: #2c3e50; margin-bottom: 5px; }
        p { color: #7f8c8d; font-size: 14px; margin-bottom: 25px; }
        .upload-area { border: 2px dashed #3498db; padding: 30px; border-radius: 8px; background: #fbfcfd; cursor: pointer; margin-bottom: 20px; transition: background 0.2s; }
        .upload-area:hover { background: #f2f8fc; }
        input[type="file"] { display: none; }
        label { color: #3498db; font-weight: bold; cursor: pointer; display: block; }
        .btn { background: #2ecc71; color: white; border: none; padding: 14px 20px; font-size: 16px; border-radius: 6px; cursor: pointer; width: 100%; font-weight: bold; transition: background 0.2s; }
        .btn:hover { background: #27ae60; }
        #result { margin-top: 25px; padding: 15px; border-radius: 6px; display: none; font-size: 18px; font-weight: bold; }
        .success { background: #e8f8f5; color: #117a65; border: 1px solid #a3e4d7; }
        .error { background: #fdedec; color: #922b21; border: 1px solid #f5b7b1; }
        #file-name { margin-top: 10px; font-size: 13px; color: #555; font-style: italic; }
    </style>
</head>
<body>
    <div class="card">
        <h2>🖼️ Landscape Classifier</h2>
        <p>Upload a photo to test your fine-tuned ResNet50 model</p>
        
        <form id="uploadForm">
            <div class="upload-area" onclick="document.getElementById('fileInput').click()">
                <label id="uploadLabel">📁 Click to browse image file</label>
                <input type="file" id="fileInput" name="file" accept="image/*" required onchange="showFileName(this)">
                <div id="file-name"></div>
            </div>
            <button type="submit" class="btn">Predict Landscape Type</button>
        </form>
        
        <div id="result"></div>
    </div>

    <script>
        function showFileName(input) {
            const name = input.files[0] ? input.files[0].name : "";
            document.getElementById('file-name').innerText = name ? "Selected: " + name : "";
        }

        document.getElementById('uploadForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const fileInput = document.getElementById('fileInput');
            if (!fileInput.files[0]) return;

            const formData = new FormData();
            formData.append('file', fileInput.files[0]);

            const resultDiv = document.getElementById('result');
            resultDiv.style.display = 'block';
            resultDiv.className = 'success';
            resultDiv.style.color = '#117a65';
            resultDiv.innerText = '🧠 Running inference model...';

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                
                if (data.status === 'success') {
                    resultDiv.className = 'success';
                    resultDiv.innerHTML = `Prediction: <span style="font-size: 22px; color: #196f3d;">${data.prediction}</span>`;
                } else {
                    resultDiv.className = 'error';
                    resultDiv.innerText = 'Error: ' + (data.error || 'Unknown classification issue');
                }
            } catch (err) {
                resultDiv.className = 'error';
                resultDiv.innerText = 'Failed to process response from the container backend.';
            }
        });
    </script>
</body>
</html>
"""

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
    # Returns the beautiful visual web interface directly to your browser layout
    return HTML_FRONTEND

if __name__ == '__main__':
    # Run server on port 5000, exposed globally (0.0.0.0) for easy container access later
    app.run(host='0.0.0.0', port=5000, debug=False)