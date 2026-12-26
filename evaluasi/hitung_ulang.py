"""Hitung ulang akurasi FreshScan GPT tanpa gambar uji yang punya salinan di data latih.

Cara pakai, dari folder utama repo (butuh dataset/ dan dua berkas .pth di models/):
    python evaluasi/hitung_ulang.py
Butuh: torch, torchvision, scikit-learn, numpy, pillow.
"""
import re, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torchvision import datasets, models, transforms

AKAR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
BATAS = 0.97   # kemiripan isi gambar; pasangan di atas angka ini dianggap foto yang sama
alat = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Split yang sama dengan saat training: 70/15/15, stratified, seed 42
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
data = datasets.ImageFolder(AKAR / "dataset", tf)
label = np.array(data.targets)
latih, sisa = train_test_split(np.arange(len(label)), test_size=0.3, stratify=label, random_state=42)
_, uji = train_test_split(sisa, test_size=0.5, stratify=label[sisa], random_state=42)

# 2. Salinan menurut nama: buang awalan/akhiran augmentasi, lalu bandingkan nama aslinya
def nama_asli(berkas):
    s = Path(berkas).name.lower()
    s = re.sub(r"^(rotated_by_\d+_|vertical_flip_|translation_|saltandpepper_)+", "", s)
    s = re.sub(r"\.(jpe?g|png)_0_\d+\.(jpe?g|png)$", "", s)
    s = re.sub(r"\.(jpe?g|png)$", "", s)
    m = re.match(r"^((?:20\d{6}_\d{6}|img_?\d{8}_?\d{6}(?:_\d)?|img\d{14}(?:_\d\d)?))_\d{4,6}$", s)
    return m.group(1) if m else s
asli = [(k, nama_asli(b)) for b, k in data.samples]
di_latih = {asli[i] for i in latih}
sama_nama = np.array([asli[i] in di_latih for i in uji])

# 3. Salinan menurut isi: gambar 32x32 abu-abu, korelasi tertinggi dengan data latih
#    di 8 posisi (4 putaran, dengan dan tanpa cermin)
def kecil(i):
    im = Image.open(data.samples[i][0]); im.draft("L", (96, 96))
    return np.asarray(im.convert("L").resize((32, 32), Image.BOX), "f4")
def normal(a):
    a = a.reshape(len(a), -1); a = a - a.mean(1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
L, U = normal(np.stack([kecil(i) for i in latih])), np.stack([kecil(i) for i in uji])
mirip = np.full(len(uji), -1.0)
for cermin in (U, U[:, :, ::-1]):
    for putar in range(4):
        v = normal(np.rot90(cermin, putar, (1, 2)))
        for a in range(0, len(v), 1024):
            mirip[a:a + 1024] = np.maximum(mirip[a:a + 1024], (v[a:a + 1024] @ L.T).max(1))
bersih = ~sama_nama & (mirip < BATAS)

# 4. Dua model asli
class CNN(nn.Module):
    def __init__(s, n):
        super().__init__(); c = [3, 16, 32, 64, 128, 256]
        for i in range(1, 6):
            setattr(s, f"conv{i}", nn.Conv2d(c[i - 1], c[i], 3, padding=1)); setattr(s, f"bn{i}", nn.BatchNorm2d(c[i]))
        s.fc1, s.fc2 = nn.Linear(256 * 7 * 7, 512), nn.Linear(512, n)
    def forward(s, x):
        for i in range(1, 6): x = F.max_pool2d(F.relu(getattr(s, f"bn{i}")(getattr(s, f"conv{i}")(x))), 2)
        return s.fc2(F.relu(s.fc1(x.flatten(1))))
resnet = models.resnet50()
resnet.fc = nn.Sequential(nn.Dropout(.5), nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(.3), nn.Linear(512, 44))
def muat(m, berkas):
    sd = torch.load(AKAR / "models" / berkas, map_location="cpu", weights_only=True)
    m.load_state_dict(sd.get("model_state_dict", sd)); return m.eval().to(alat)
daftar = {"CNN dari nol": muat(CNN(44), "model_freshness_cnn_final.pth"),
          "ResNet-50": muat(resnet, "model_freshness_resnet50.pth")}
isi = torch.utils.data.DataLoader(torch.utils.data.Subset(data, uji.tolist()), batch_size=64)
tebak = {n: [] for n in daftar}
with torch.no_grad():
    for x, _ in isi:
        for n, m in daftar.items(): tebak[n].append(m(x.to(alat)).argmax(1).cpu().numpy())

# 5. Laporan
y = label[uji]
print(f"Salinan menurut nama: {sama_nama.sum()} | hanya menurut isi: {(~sama_nama & (mirip >= BATAS)).sum()} | total: {(~bersih).sum()} dari {len(uji)}")
for nama, pilih in (("Semua gambar uji", np.ones(len(uji), bool)), ("Tanpa salinan", bersih)):
    kelas = np.unique(y[pilih])
    for n in daftar:
        t = np.concatenate(tebak[n])[pilih]; benar = (t == y[pilih])
        print(f"{nama} | {n}: n={pilih.sum()}, kelas={len(kelas)}, salah={(~benar).sum()}, akurasi={benar.mean()*100:.2f}%, "
              f"macro F1={f1_score(y[pilih], t, labels=kelas, average='macro'):.4f}")
