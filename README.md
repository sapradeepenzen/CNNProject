# CNN Image Classifier

A 3-class convolutional neural network image classifier built with **TensorFlow/Keras** and served via **FastAPI**.  
Default classes: **cats**, **dogs**, **wild** animals.

---

## Project Structure

```
CNNApp/
├── notebook/
│   └── train_model.ipynb     ← training, evaluation, model export
├── dataset/
│   ├── cats/                 ← place cat images here (JPG/PNG)
│   ├── dogs/                 ← place dog images here
│   └── wild/                 ← place wild-animal images here
├── model/
│   ├── image_classifier.keras  ← generated after training
│   └── class_names.json        ← generated after training
├── app/
│   ├── main.py               ← FastAPI web server
│   └── utils.py              ← prediction helpers
├── requirements.txt
├── README.md
├── .gitignore
└── render.yaml               ← Render.com deployment config
```

---

## Dataset Setup

You need at least **50 images per class** for reasonable accuracy.

### Option A — Download from Kaggle (recommended)
1. Install Kaggle CLI: `pip install kaggle`
2. Download Animals-10: `kaggle datasets download -d alessiocorrado99/animals10`
3. Copy 3 class folders into `dataset/cats`, `dataset/dogs`, `dataset/wild`

### Option B — Manual download
- [Pixabay](https://pixabay.com) — free high-res images
- [Unsplash](https://unsplash.com) — free photos

> **Tip:** 150–200 images per class is enough for training on CPU in ~10 minutes.

---

## How to Train

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter notebook notebook/train_model.ipynb

# 4. Run all cells — the model saves to model/image_classifier.keras
```

---

## How to Run Locally

```bash
# From the project root, with venv activated:
cd app
uvicorn main:app --reload --port 8000
```

Open your browser at **http://localhost:8000**

- Upload any image → click **Classify Image** → see the predicted class + confidence scores.

### Test via curl

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/your/image.jpg"
```

---

## Deployment Options

### Best Option: Render.com (Free Tier)

Render supports Python web services with no size limits — perfect for TensorFlow.

1. Push this repo to GitHub.
2. Go to [render.com](https://render.com) → **New Web Service**.
3. Connect your GitHub repo.
4. Render auto-detects `render.yaml` and configures the service.
5. Set environment variable `PORT=8000` if needed.
6. Click **Deploy** — your app will be live at `https://your-app.onrender.com`.

### Why Not Vercel?

Vercel serverless functions have a **50 MB deployment size limit**.  
TensorFlow alone is ~500 MB, so it cannot be deployed to Vercel for inference.

**Vercel-friendly alternative:** Deploy only a lightweight HTML/JS frontend to Vercel and point its API calls to a Render or Railway backend.

### Other Free Options

| Platform | Free Tier | Notes |
|----------|-----------|-------|
| **Render.com** | 750 hrs/month | Best for this project |
| **Railway** | $5 credit/month | Easy setup |
| **Hugging Face Spaces** | Free GPU | Excellent for ML demos |
| **Fly.io** | 3 VMs free | Requires Docker |

---

## Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `FileNotFoundError: model not found` | Run the training notebook first |
| `No module named 'tensorflow'` | Activate venv and run `pip install -r requirements.txt` |
| `CUDA / GPU errors` | TensorFlow will fall back to CPU — safe to ignore |
| Port 8000 already in use | Use `uvicorn main:app --port 8001` |
| `PIL cannot identify image` | Convert image to standard JPG/PNG |
| Low accuracy (<60%) | Add more images or increase EPOCHS in notebook |

---

## Git Workflow

```bash
git add .
git commit -m "feat: initial CNN classifier"
git push origin feature/cnn-classifier
```

Create a PR on GitHub to merge into `main`.

---

## Tech Stack

- **Model:** TensorFlow 2.x / Keras — 3-block CNN
- **Server:** FastAPI + Uvicorn
- **Frontend:** Vanilla HTML/CSS/JS (no framework)
- **Training:** Jupyter Notebook
