# Cek Kalori Makanan

Aplikasi web untuk mengenali jenis makanan dari foto, lalu memperkirakan kalorinya.

- **Website:** (https://kalorikamu.vercel.app/)
- **Repository:** (https://github.com/Ananta-maker/kalori-web/tree/main)

## Fitur
- Upload foto (klik atau seret ke "piring")
- Ambil foto langsung dari kamera
- Input berat dalam gram (kosong = porsi standar)
- Perkiraan kalori dan tingkat keyakinan model
- Dua tebakan alternatif jika hasil pertama salah
- Riwayat cek dan total kalori (tersimpan di browser pengguna)

## Model
- Kasus: klasifikasi citra, 13 kelas
- Arsitektur: MobileNetV3-Small (transfer learning, PyTorch)
- Training: 3 epoch dengan feature extractor dibekukan, lalu 10 epoch fine-tuning
- Pembagian data: 70% train, 15% validasi, 15% test
- Format bobot: `model/food.pt` dan `model/food.onnx`
- Dataset: [Indonesian Food Dataset (Kaggle)](https://www.kaggle.com/datasets/rizkyyk/dataset-food-classification)

**Hasil pada 779 gambar test:** akurasi 91%, macro F1 0,91. Kelas terbaik Burger (F1 1,00), terendah Rendang (F1 0,85).

Kalori **tidak** diprediksi model. Model hanya menebak jenis makanan, lalu `kalori = kkal per 100 g × berat / 100` berdasarkan tabel `kalori.json`. Nilai di tabel adalah perkiraan.

## Arsitektur dan Alur Jaringan
```
Browser ──GET /──────────────► Vercel (FastAPI) ──► static/index.html
Browser ──POST /predict──────► preprocess ──► ONNX Runtime ──► kalori.json
Browser ◄────── JSON ─────────
```
1. Pengguna membuka link HTTPS. Browser mengirim `GET /` dan menerima halaman web.
2. Pengguna memilih foto. JavaScript mengecilkannya (sisi terpanjang maks. 1024 px).
3. Browser mengirim `POST /predict` berformat `multipart/form-data` (`file`, `gram`).
4. Server memvalidasi file, melakukan preprocessing, dan menjalankan model.
5. Server membalas JSON, lalu halaman menampilkan hasilnya tanpa reload.

**Deployment:** kode di GitHub terhubung ke Vercel, sehingga setiap commit dideploy ulang otomatis. Di Vercel, FastAPI berjalan sebagai serverless function, jadi port dan HTTPS diurus platform. Saat lokal, Uvicorn melakukan *port binding* ke `127.0.0.1:8000`.

## Bedah Kode Inti

### 1. Preprocessing (`preprocess.py`)
```python
img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
img = ImageOps.fit(img, (224, 224), Image.BILINEAR)
return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
```
Rotasi foto diperbaiki, gambar dipotong tengah menjadi 224×224, urutan diubah ke (channel, tinggi, lebar), dan nilai dijadikan 0–1. Fungsi ini dipakai saat training dan di server agar konsisten. Normalisasi ImageNet ada di dalam model.

### 2. Inferensi (`app.py`)
```python
z = session.run(None, {"image": x})[0][0]
probs = np.exp(z - z.max())
probs /= probs.sum()
```
ONNX Runtime menghasilkan skor mentah (logits) untuk 13 kelas. Softmax mengubahnya menjadi probabilitas, lalu diambil 3 teratas. Model dimuat di luar fungsi request, sehingga tidak dimuat ulang pada tiap request.

### 3. Routing API (`app.py`)
| Method | Path | Fungsi |
|---|---|---|
| GET | `/` | Menampilkan halaman web |
| GET | `/health` | Mengecek server hidup |
| POST | `/predict` | Menerima foto, mengembalikan prediksi |

Error: `413` jika file lebih dari 5 MB, `400` jika bukan gambar, `422` jika berat di luar 0–2000 g.

Contoh respons (bentuknya, angka hanya ilustrasi):
```json
{"hasil": [{"nama": "Sate", "yakin": 0.93, "gram": 100, "kkal": 220}]}
```

## Menjalankan Secara Lokal
```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app:app --reload
```
Training ulang (di Google Colab, dataset di folder `dataset`): `pip install onnx onnxscript`, lalu `python train.py`.

## Keterbatasan
- Hanya mengenal 13 jenis makanan. Foto lain tetap akan ditebak sebagai salah satunya.
- Berat tidak diukur dari foto.
- Kalori adalah perkiraan, bukan hasil pengukuran gizi.
