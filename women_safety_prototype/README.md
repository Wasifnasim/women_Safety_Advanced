# Women Safety Analytics — Prototype

Real-time surveillance system using 100% pre-trained models.
No training required. Just install and run.

---

## Models used (all pre-trained, auto-downloaded)

| Model      | Size    | Purpose                          |
|------------|---------|----------------------------------|
| YOLOv8n    | ~6 MB   | Person detection in video frames |
| DeepFace   | ~500 MB | Gender classification from face  |
| MediaPipe  | ~25 MB  | Pose estimation for SOS gesture  |

---

## Step-by-step setup

### Step 1 — Install Python 3.10 or 3.11
Download from https://python.org
During install, CHECK the box "Add Python to PATH"

Verify:
```
python --version
```

---

### Step 2 — Open a terminal in the project folder

Windows: Right-click the folder → "Open in Terminal"
Mac/Linux: cd into the folder

---

### Step 3 — Create a virtual environment

```bash
python -m venv venv
```

Activate it:
- Windows:   venv\Scripts\activate
- Mac/Linux: source venv/bin/activate

You'll see (venv) in your terminal — that means it worked.

---

### Step 4 — Install all dependencies

```bash
pip install -r requirements.txt
```

This takes 5–10 minutes. Let it finish completely.

---

### Step 5 — Run the app

```bash
streamlit run app.py
```

The browser will open automatically at http://localhost:8501

---

### Step 6 — First run (model downloads)

The FIRST time you run:
- YOLOv8 downloads yolov8n.pt (~6 MB)  — takes ~10 seconds
- DeepFace downloads gender model (~500 MB) — takes 1–3 minutes
- MediaPipe is bundled in the pip package

After first run, all models are cached. Subsequent runs start instantly.

---

## Running without a camera (Demo Mode)

In the sidebar, select "Demo mode (no camera)"
The app will show a pre-built demo scene with fake detections.
Perfect for showing your project incharge without a camera.

---

## Project structure

```
women_safety_prototype/
├── app.py            ← Main Streamlit dashboard (run this)
├── detector.py       ← YOLOv8 + DeepFace integration
├── analytics.py      ← Alert logic (surrounded, lone woman, etc.)
├── sos_detector.py   ← MediaPipe SOS gesture detection
├── database.py       ← SQLite alert storage
├── requirements.txt  ← All dependencies
└── data/
    └── alerts.db     ← Auto-created on first run
```

---

## Troubleshooting

**DeepFace install fails:**
```bash
pip install deepface --no-deps
pip install tf-keras
```

**Camera not found:**
- Try selecting "Webcam (1)" in sidebar
- Or use Demo Mode

**Port already in use:**
```bash
streamlit run app.py --server.port 8502
```
