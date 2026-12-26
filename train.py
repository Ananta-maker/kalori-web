"""Training MobileNetV3 (PyTorch) untuk mengenali makanan, lalu ekspor ke ONNX. Jalankan di Colab GPU."""
import json, os
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from preprocess import preprocess

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Cari folder yang berisi folder-folder kelas
root = next((Path(d) for d, subs, _ in os.walk("dataset") if len(subs) >= 10), None)
if root is None:
    raise SystemExit("Folder kelas tidak ditemukan di dalam 'dataset'.")
classes = sorted(p.name for p in root.iterdir() if p.is_dir())
items = [(p, i) for i, c in enumerate(classes) for p in sorted((root / c).rglob("*"))
         if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
print(classes, len(items), "gambar")

# 2. Split 70% train, 15% validasi, 15% test
train, rest = train_test_split(items, test_size=0.3, stratify=[y for _, y in items], random_state=42)
val, test = train_test_split(rest, test_size=0.5, stratify=[y for _, y in rest], random_state=42)

class Foods(Dataset):
    def __init__(self, data, augment=None):
        self.data, self.augment = data, augment
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        path, label = self.data[i]
        x = torch.from_numpy(preprocess(path))
        return (self.augment(x) if self.augment else x), label

aug = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
                          transforms.ColorJitter(0.2, 0.2, 0.2)])
loader = lambda d, a=None: DataLoader(Foods(d, a), batch_size=32, shuffle=a is not None, num_workers=2)
train_dl, val_dl, test_dl = loader(train, aug), loader(val), loader(test)

# 3. Model: normalisasi ditaruh di dalam model supaya server tidak perlu mengulanginya
class FoodNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = models.mobilenet_v3_small(weights="DEFAULT")
        self.net.classifier[3] = nn.Linear(self.net.classifier[3].in_features, n)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):
        return self.net((x - self.mean) / self.std)

model = FoodNet(len(classes)).to(device)
loss_fn = nn.CrossEntropyLoss()

@torch.no_grad()
def predict(dl):
    model.eval()
    out = [(model(x.to(device)).argmax(1).cpu(), y) for x, y in dl]
    return torch.cat([p for p, _ in out]), torch.cat([y for _, y in out])

best = 0
def fit(epochs, lr, freeze):
    global best
    for p in model.net.features.parameters():
        p.requires_grad = not freeze
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for epoch in range(epochs):
        model.train()
        if freeze:
            model.net.features.eval()
        for x, y in train_dl:
            opt.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            opt.step()
        p, y = predict(val_dl)
        acc = (p == y).float().mean().item()
        print(f"epoch {epoch + 1}: akurasi validasi {acc:.2%}")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), "model/food.pt")

os.makedirs("model", exist_ok=True)
fit(3, 1e-3, freeze=True)
fit(10, 1e-4, freeze=False)

# 4. Evaluasi model terbaik pada data test
model.load_state_dict(torch.load("model/food.pt"))
p, y = predict(test_dl)
print(classification_report(y, p, target_names=classes))

# 5. Ekspor ONNX
model.cpu().eval()
torch.onnx.export(model, (torch.zeros(1, 3, 224, 224),), "model/food.onnx",
                  input_names=["image"], output_names=["logits"], external_data=False)
Path("model/classes.json").write_text(json.dumps(classes))
print("Selesai: model/food.onnx")
