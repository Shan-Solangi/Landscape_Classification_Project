# Landscape Image Classifier

Recognises six types of scene in a photo: **buildings, forest, glacier, mountain, sea and street**.

**Final test accuracy: 91.77%** (from the training notebook)

**Built with:** Python, PyTorch, ResNet-50, Flask, Docker, GitHub Actions

## What it does

- Uses transfer learning on a ResNet-50 model
- Provides a web page where you upload a photo and get a prediction
- Offers the same prediction through a `POST /predict` API
- Builds its Docker image automatically with GitHub Actions

## Quick start

The trained model is included, so the download is about 90 MB.

```bash
git clone https://github.com/Shan-Solangi/Landscape_Classification_Project.git
cd Landscape_Classification_Project
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000 and upload a photo.

**Use Docker**

```bash
docker build -t landscape-classifier .
docker run -p 5000:5000 landscape-classifier
```

**Call the API**

```bash
curl -F "file=@photo.jpg" http://localhost:5000/predict
```

## Files

| File | Purpose |
|---|---|
| `AI_Semester_Project.ipynb` | Training and results |
| `Train.py` | Training script |
| `Inference.py` | Predicts one image from the command line |
| `app.py` | Flask web page and API |
| `Project Report.pdf` | Full project report |

## Author

Shan Ali · [LinkedIn](https://www.linkedin.com/in/itxme-shan-ali) · shanalisolangipk@gmail.com
