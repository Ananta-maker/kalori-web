import io, json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from preprocess import preprocess

BASE = Path(__file__).parent
app = FastAPI(title="Cek Kalori Makanan")
session = ort.InferenceSession(str(BASE / "model" / "food.onnx"), providers=["CPUExecutionProvider"])
classes = json.loads((BASE / "model" / "classes.json").read_text())
kalori = json.loads((BASE / "kalori.json").read_text())

def info(name):
    key = name.lower().replace("-", " ").replace("_", " ").split("(")[0].strip()
    key = "soto" if key.startswith("soto") else key
    return kalori.get(key)

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(file: UploadFile = File(...), gram: float | None = Form(None, gt=0, le=2000)):
    data = file.file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "Ukuran gambar maksimal 5 MB.")
    try:
        x = preprocess(io.BytesIO(data))[None]
    except Exception:
        raise HTTPException(400, "File bukan gambar yang valid.")
    z = session.run(None, {"image": x})[0][0]
    probs = np.exp(z - z.max())
    probs /= probs.sum()                                   # softmax
    results = []
    for i in probs.argsort()[::-1][:3]:
        data_kalori = info(classes[i])
        berat = gram or (data_kalori["porsi"] if data_kalori else None)
        results.append({
            "nama": classes[i], "yakin": float(probs[i]), "gram": berat,
            "kkal": round(data_kalori["kkal"] * berat / 100) if data_kalori else None,
        })
    return {"hasil": results}
