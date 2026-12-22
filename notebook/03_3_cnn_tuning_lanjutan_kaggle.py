# =============================================================================
# 03_3 — CNN FINE-TUNING: TUNING LANJUTAN (PUTARAN 2) DAN MODEL CNN FINAL
# Dijalankan di Kaggle (GPU Tesla T4), satu CNN per sesi.
#
# Tetap mengikuti Kaya (2025):
#   - CNN pretrained ImageNet: ResNet18, Xception, ResNet50
#   - Epoch 10, batch size 16, validasi setiap 20 iterasi
#
# Titik awal = hasil putaran 1 (03_1):
#   ResNet18 sgdm 0,01 | Xception adam 0,0001 | ResNet50 sgdm 0,01.
#   Pengaturan lain sama dengan putaran 1.
#
# Faktor yang diuji (pengaturan yang tidak ditulis Kaya). Dasar: contoh resmi
# transfer learning MATLAB (MathWorks), karena Kaya memakai MATLAB.
#   B. Learning rate lapisan klasifikasi: sama (0) | 10 kali lebih besar (1)
#   C. Augmentasi data train: tanpa (0) | geser acak X dan Y maks. 30 piksel (1)
#      Tanpa pencerminan, karena citra berupa montase 6 panel sensor.
#   D. Pengacakan data train: sekali di awal (0) | setiap epoch (1)
#   A. Model yang dipakai: checkpoint validation loss terendah (0) |
#      model di akhir pelatihan (1)
#   8 kombinasi (B, C, D) x seed 42, 43, 44 = 24 pelatihan per CNN.
#   Setiap pelatihan menghasilkan model A0 dan A1 -> 16 kandidat per CNN.
#
# Pemeriksaan keterulangan:
#   Kombinasi B0 C0 D0 A0 harus menghasilkan nilai validasi yang sama dengan
#   putaran 1. Bila berbeda, kode berhenti.
#
# Aturan pemilihan (hanya memakai data validasi):
#   1. Kandidat terpilih = rata-rata F1-score validasi 3 seed tertinggi.
#      Jika seri: faktor yang diubah paling sedikit.
#   2. Dari kandidat terpilih, dipakai seed dengan validation loss terendah.
#   3. Data test dihitung sekali setelah pemilihan selesai.
#   Model terpilih = model CNN final; fitur GAP-nya dipakai pada tahap boosting.
#
# Output di Kaggle : hasil_cnn_v5r2/, gambar_v5r2/, fitur_gap_v5final/, model_v5r2/,
#                    log/03d_output_<CNN>.txt
# Setelah diunduh  : dipindah ke cnn_final/ (hasil, gambar, fitur_gap, model);
#                    label versi pada nama folder dan file dihapus.
# Lanjutan: hasil ketiga CNN digabung di 03_4_gabung_cnn_final.
# =============================================================================

# =============================================================================
# PERSIAPAN
# MODE_UJI = True  : uji coba singkat untuk memastikan kode berjalan (tidak dipakai)
# MODE_UJI = False : putaran 2 penuh (hasil yang dilaporkan)
# CNN_DIJALANKAN   : CNN yang dilatih pada sesi ini
# =============================================================================
MODE_UJI = False
CNN_DIJALANKAN = ["ResNet50"]                       # "ResNet18", "Xception", atau "ResNet50"
HAPUS_MODEL_TIDAK_TERPILIH = True

SEEDS = [42, 43, 44]

import gc
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# --- Lokasi data (dicari otomatis di dalam /kaggle/input)
ditemukan = sorted(Path("/kaggle/input").rglob("scalogram_index.csv"))
assert ditemukan, "scalogram_index.csv tidak ditemukan. Pastikan dataset har70-scalogram sudah ditambahkan."
FOLDER_DATA = ditemukan[0].parent
assert (FOLDER_DATA / "scalogram").is_dir(), f"Folder scalogram/ tidak ada di {FOLDER_DATA}"

# --- Lokasi hasil
FOLDER_PROYEK = Path("/kaggle/working")
FOLDER_KERJA = FOLDER_PROYEK / "uji_03d" if MODE_UJI else FOLDER_PROYEK
FOLDER_MODEL = FOLDER_KERJA / "model_v5r2"
FOLDER_HASIL = FOLDER_KERJA / "hasil_cnn_v5r2"
FOLDER_GAP = FOLDER_KERJA / "fitur_gap_v5final"
FOLDER_GAMBAR = FOLDER_KERJA / "gambar_v5r2"
FOLDER_LOG = FOLDER_KERJA / "log"
for f in [FOLDER_MODEL, FOLDER_HASIL, FOLDER_GAP, FOLDER_GAMBAR, FOLDER_LOG]:
    f.mkdir(parents=True, exist_ok=True)

KELAS = ["walking", "shuffling", "standing"]       # urutan kelas sama seperti Kaya (2025)
KODE_LABEL = ["1", "3", "6"]                        # kode label HAR70+ untuk sumbu confusion matrix

# --- Pengaturan dari Kaya (2025), Subbab III.B dan Table II (sama dengan 03b/03c)
EPOCH = 10
BATCH_SIZE = 16
VALIDASI_SETIAP = 20                                # iterasi

# --- Basis per CNN = hasil putaran 1 (03c)
ARSITEKTUR = {
    "ResNet18": {"timm": "resnet18.tv_in1k", "solver": "sgdm", "lr": 0.01, "lr_kaya": 0.01},
    "Xception": {"timm": "legacy_xception.tf_in1k", "solver": "adam", "lr": 0.0001, "lr_kaya": 0.01},
    "ResNet50": {"timm": "resnet50.tv_in1k", "solver": "sgdm", "lr": 0.01, "lr_kaya": 0.001},
}
SOLVER_KAYA = "sgdm"

# --- Nilai bawaan MATLAB trainingOptions (tidak ditulis Kaya, sama dengan 03b/03c)
MOMENTUM = 0.9
L2 = 1e-4
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8

# --- Faktor putaran 2 
FAKTOR_LR_HEAD = 10                                 # B1: WeightLearnRateFactor = BiasLearnRateFactor = 10
TRANSLASI_MAKS = 30                                 # C1: RandXTranslation = RandYTranslation = [-30, 30]
LABEL_B = {0: "head 1x", 1: "head 10x"}
LABEL_C = {0: "tanpa augmentasi", 1: "translasi +-30 px"}
LABEL_D = {0: "once", 1: "every-epoch"}
LABEL_A = {0: "checkpoint val loss terendah", 1: "model akhir"}

# --- Hasil Kaya (2025) sebagai pembanding
KAYA_TABEL_II = {"ResNet18": "3 min 18 sec", "Xception": "9 min 48 sec", "ResNet50": "10 min 41 sec"}
KAYA_TABEL_III_IV = {  # train acc, val acc, test acc, recall, precision, F1
    "ResNet18": (99.00, 88.00, 90.80, 85.90, 88.90, 87.37),
    "Xception": (100.00, 87.50, 90.80, 87.20, 87.20, 87.20),
    "ResNet50": (100.00, 86.60, 89.10, 83.77, 85.60, 84.67),
}

# --- Hasil v3 (03b, val_loss_terendah), disalin dari log/03b_output.txt (dicocokkan 03c_gabung)
V3_TABEL_II = {"ResNet18": ("sgdm", 0.01, "2 min 43 sec"),
               "Xception": ("sgdm", 0.01, "11 min 29 sec"),
               "ResNet50": ("sgdm", 0.001, "4 min 45 sec")}
V3_TABEL_III = {"ResNet18": (90.78, 88.37, 88.30), "Xception": (92.75, 89.75, 89.14),
                "ResNet50": (95.84, 89.75, 88.02)}
V3_TABEL_IV = {"ResNet18": (88.30, 84.03, 84.36, 84.19), "Xception": (89.14, 84.95, 85.66, 85.30),
               "ResNet50": (88.02, 83.28, 84.04, 83.66)}

# --- Hasil v5 putaran 1 (03c), disalin dari log/03c_gabung_output.txt
P1_TABEL_II = {"ResNet18": ("sgdm", 0.01, 42, "2 min 40 sec"),
               "Xception": ("adam", 0.0001, 44, "13 min 9 sec"),
               "ResNet50": ("sgdm", 0.01, 44, "4 min 48 sec")}
P1_TABEL_III = {"ResNet18": (90.78, 88.37, 88.30), "Xception": (94.35, 89.47, 88.58),
                "ResNet50": (91.08, 89.20, 88.58)}
P1_TABEL_IV = {"ResNet18": (88.30, 84.03, 84.36, 84.19), "Xception": (88.58, 84.11, 84.35, 84.23),
               "ResNet50": (88.58, 84.82, 84.71, 84.76)}
# Acuan pemeriksaan keterulangan: val loss dan val F1 (setelah finalisasi BN) konfigurasi
# basis putaran 1 per seed, disalin dari log/03c_output_<CNN>.txt. (val_loss, val_f1, desimal F1)
# Pemeriksaan presisi penuh terhadap hasil_cnn_v5/tuning_<CNN>.csv dilakukan lagi di 03_4_gabung_cnn_final.
P1_ACUAN = {
    "ResNet18": {42: (0.2302, 83.56, 2), 43: (0.2486, 87.42, 2), 44: (0.2487, 86.27, 2)},
    "Xception": {42: (0.2511, 87.0622, 4), 43: (0.2610, 87.8982, 4), 44: (0.2440, 85.5462, 4)},
    "ResNet50": {42: (0.2417, 86.4515, 4), 43: (0.2482, 85.0752, 4), 44: (0.2395, 85.5487, 4)},
}
# Toleransi di Kaggle = selisih pembulatan angka log saja.
# Toleransi 1e-4 dipakai pada pemeriksaan presisi penuh di 03_4_gabung_cnn_final.

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True          # agar hasil dapat diulang
torch.backends.cudnn.benchmark = False

for nama in CNN_DIJALANKAN:
    assert nama in ARSITEKTUR, f"Nama CNN tidak dikenal: {nama}"

if MODE_UJI:
    KONFIGURASI = [(0, 0, 0), (1, 1, 1)]           # (B, C, D)
    SEEDS_DIPAKAI = SEEDS[:1]
    EPOCH_DIPAKAI = 2                               # 2 epoch agar shuffle every-epoch ikut teruji
else:
    KONFIGURASI = list(itertools.product([0, 1], repeat=3))   # (0,0,0) pertama -> pemeriksaan dini
    SEEDS_DIPAKAI = SEEDS
    EPOCH_DIPAKAI = EPOCH


class CatatOutput:
    """Menampilkan output di layar sekaligus menyimpannya ke file log."""
    def __init__(self, path):
        self.terminal = sys.stdout
        self.file = open(path, "w", encoding="utf-8")

    def write(self, teks):
        self.terminal.write(teks)
        self.file.write(teks)
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()


if hasattr(sys.stdout, "terminal"):                 # jika sel dijalankan ulang di notebook
    sys.stdout = sys.stdout.terminal
NAMA_LOG = f"03d_output_{'_'.join(CNN_DIJALANKAN)}{'_uji' if MODE_UJI else ''}.txt"
sys.stdout = CatatOutput(FOLDER_LOG / NAMA_LOG)


def judul(teks):
    print("\n" + "=" * 75)
    print(teks)
    print("=" * 75)


def teks_waktu(detik):
    return f"{int(detik // 60)} min {int(detik % 60)} sec"


judul("PERSIAPAN")
print("Mode uji coba :", MODE_UJI)
print("CNN dijalankan:", CNN_DIJALANKAN)
print("Konfigurasi   : (B, C, D) =", KONFIGURASI)
print("Seed          :", SEEDS_DIPAKAI, "| epoch:", EPOCH_DIPAKAI)
print("Perangkat     :", DEVICE)
if DEVICE == "cuda":
    print("GPU           :", torch.cuda.get_device_name(0),
          f"({torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f} GB)")
else:
    print("PERINGATAN: GPU tidak aktif. Atur Accelerator ke GPU T4 x2.")
print("PyTorch       :", torch.__version__, "| timm:", timm.__version__)
print("Folder data   :", FOLDER_DATA)
print("Catatan L2    : weight_decay = 1e-4 pada semua parameter, termasuk bias dan BN (sama dengan")
print("                03b/03c; bawaan MATLAB BiasL2Factor = 0). Tidak diubah (keputusan 14 Nov 2026).")
print("Catatan B1    : lapisan klasifikasi (model.get_classifier()) memakai lr = 10 x lr dasar,")
print("                weight decay sama; B0 memakai satu kelompok parameter seperti 03c.")
print("Catatan C1    : translasi bilangan bulat piksel, acak seragam di [-30, 30] per sumbu,")
print("                diterapkan pada tensor [0, 1] setelah resize, isian 0, lalu normalisasi.")
print("Catatan D1    : urutan epoch e = train.sample(frac=1, random_state=seed + 1000*(e-1));")
print("                epoch 1 sama dengan shuffle 'once'.")
index = pd.read_csv(FOLDER_DATA / "scalogram_index.csv")
index["y"] = index["kelas"].map({k: i for i, k in enumerate(KELAS)})
print(pd.crosstab(index["kelas"], index["subset"]).loc[KELAS, ["train", "val", "test"]])


# =============================================================================
# CNN FINE-TUNING — LANGKAH 1: Membaca citra scalogram (sama dengan 03b/03c)
# =============================================================================
class DatasetScalogram(Dataset):
    def __init__(self, tabel, transform):
        self.tabel = tabel.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.tabel)

    def __getitem__(self, i):
        baris = self.tabel.iloc[i]
        citra = Image.open(FOLDER_DATA / baris["path"]).convert("RGB")
        return self.transform(citra), int(baris["y"])


def geser_isi_nol(x, dx, dy):
    """Menggeser tensor C x H x W sejauh dx (kanan +) dan dy (bawah +) piksel; area kosong = 0."""
    hasil = torch.zeros_like(x)
    _, H, W = x.shape
    sx0, sx1 = max(0, -dx), min(W, W - dx)
    sy0, sy1 = max(0, -dy), min(H, H - dy)
    if sx1 > sx0 and sy1 > sy0:
        hasil[:, sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = x[:, sy0:sy1, sx0:sx1]
    return hasil


class DatasetTranslasi(Dataset):
    """C1: resize -> tensor [0, 1] -> translasi acak (isian 0) -> normalisasi.
    Pergeseran ditentukan oleh (seed, epoch, posisi data), sehingga dapat diulang
    dan tidak bergantung pada pembagian kerja DataLoader."""
    def __init__(self, tabel, transform_awal, normalisasi, seed):
        self.tabel = tabel.reset_index(drop=True)
        self.transform_awal = transform_awal
        self.normalisasi = normalisasi
        self.seed = seed
        self.epoch = 1

    def __len__(self):
        return len(self.tabel)

    def __getitem__(self, i):
        baris = self.tabel.iloc[i]
        x = self.transform_awal(Image.open(FOLDER_DATA / baris["path"]).convert("RGB"))
        dx, dy = np.random.default_rng([self.seed, self.epoch, i]).integers(-TRANSLASI_MAKS, TRANSLASI_MAKS + 1, 2)
        return self.normalisasi(geser_isi_nol(x, int(dx), int(dy))), int(baris["y"])


def buat_loader(tabel, transform, buang_sisa=False):
    # shuffle=False: urutan mengikuti tabel (pengacakan dilakukan pada tabel).
    return DataLoader(DatasetScalogram(tabel, transform), batch_size=BATCH_SIZE,
                      shuffle=False, drop_last=buang_sisa, num_workers=2,
                      pin_memory=(DEVICE == "cuda"))


def buat_loader_dataset(dataset, buang_sisa=True):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=buang_sisa,
                      num_workers=2, pin_memory=(DEVICE == "cuda"))


# =============================================================================
# EVALUATION — fungsi metrik (sama dengan 03b/03c)
# =============================================================================
@torch.no_grad()
def prediksi(model, loader):
    """Mengembalikan label aktual, probabilitas tiap kelas, dan rata-rata loss."""
    model.eval()
    semua_y, semua_prob, total_loss = [], [], 0.0
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        total_loss += loss_fn(out, y).item()
        semua_y.append(y.cpu().numpy())
        semua_prob.append(torch.softmax(out, 1).cpu().numpy())
    y = np.concatenate(semua_y)
    return y, np.concatenate(semua_prob), total_loss / len(y)


def hitung_metrik(y, pred):
    cm = np.zeros((3, 3), dtype=int)                 # baris = aktual, kolom = prediksi
    for a, p in zip(y, pred):
        cm[a, p] += 1
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(3), where=(precision + recall) > 0)
    P, R = precision.mean(), recall.mean()
    return cm, {
        "accuracy": tp.sum() / cm.sum() * 100,
        "macro_precision": P * 100,
        "macro_recall": R * 100,
        "f1_score": (2 * P * R / (P + R) * 100) if (P + R) > 0 else 0.0,
        "macro_f1_per_kelas": f1.mean() * 100,
        **{f"f1_{k}": f1[i] * 100 for i, k in enumerate(KELAS)},
    }


def bersihkan_memori():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# =============================================================================
# CNN FINE-TUNING — LANGKAH 2: Melatih satu konfigurasi (B, C, D) dan satu seed
# Untuk (B0, C0, D0) alurnya SAMA PERSIS dengan latih() di 03c, sehingga hasilnya
# dapat dicocokkan dengan putaran 1. Faktor B, C, D hanya mengubah bagian yang
# ditandai. Fungsi mengembalikan DUA state: checkpoint val loss terendah (A0)
# dan model akhir pelatihan (A1).
# =============================================================================
def buat_optimizer(model, solver, lr, b):
    if b == 0:
        params = model.parameters()                  # sama dengan 03c
    else:
        head = list(model.get_classifier().parameters())
        id_head = {id(p) for p in head}
        lain = [p for p in model.parameters() if id(p) not in id_head]
        assert head and len(lain) + len(head) == len(list(model.parameters()))
        params = [{"params": lain, "lr": lr}, {"params": head, "lr": lr * FAKTOR_LR_HEAD}]
    if solver == "sgdm":
        return torch.optim.SGD(params, lr=lr, momentum=MOMENTUM, weight_decay=L2)
    if solver == "adam":
        return torch.optim.Adam(params, lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=L2)
    raise ValueError(f"Solver tidak dikenal: {solver}")


def urutan_train(train, seed, epoch, d):
    if d == 0 or epoch == 1:
        return train.sample(frac=1, random_state=seed)               # Shuffle "once" (03c)
    return train.sample(frac=1, random_state=seed + 1000 * (epoch - 1))  # every-epoch, ber-seed


def latih(cfg, b, c, d, seed, train, transform, transform_awal, normalisasi, loader_val):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_acak = urutan_train(train, seed, 1, d)
    if c == 0:
        loader_train = buat_loader(train_acak, transform, buang_sisa=True)
    else:
        data_train = DatasetTranslasi(train_acak, transform_awal, normalisasi, seed)
        loader_train = buat_loader_dataset(data_train)

    model = timm.create_model(cfg["timm"], pretrained=True, num_classes=3).to(DEVICE)
    opt = buat_optimizer(model, cfg["solver"], cfg["lr"], b)
    loss_fn = torch.nn.CrossEntropyLoss()

    riwayat, iterasi = [], 0
    terbaik = {"val_loss": float("inf"), "iterasi": 0, "state": None}
    mulai = time.time()

    def nilai_validasi(catatan):
        nonlocal terbaik
        yv, pv, lv = prediksi(model, loader_val)
        _, mv = hitung_metrik(yv, pv.argmax(1))
        catatan.update({"val_loss": lv, "val_acc": mv["accuracy"], "val_f1": mv["f1_score"]})
        if lv < terbaik["val_loss"]:
            terbaik = {"val_loss": lv, "iterasi": iterasi,
                       "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}
        model.train()
        return mv, lv

    for epoch in range(1, EPOCH_DIPAKAI + 1):
        if epoch > 1 and d == 1:                     # D1: urutan baru setiap epoch
            train_acak = urutan_train(train, seed, epoch, d)
            if c == 0:
                loader_train = buat_loader(train_acak, transform, buang_sisa=True)
            else:
                data_train = DatasetTranslasi(train_acak, transform_awal, normalisasi, seed)
                loader_train = buat_loader_dataset(data_train)
        if c == 1:
            loader_train.dataset.epoch = epoch       # pergeseran berbeda setiap epoch
        model.train()
        for x, y in loader_train:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            iterasi += 1
            catatan = {"epoch": epoch, "iterasi": iterasi, "train_loss": loss.item(),
                       "train_acc": (out.argmax(1) == y).float().mean().item() * 100}
            if iterasi % VALIDASI_SETIAP == 0 or (MODE_UJI and iterasi % 3 == 0):
                mv, lv = nilai_validasi(catatan)
                print(f"  epoch {epoch:2d} | iterasi {iterasi:4d} | train loss {loss.item():.3f} "
                      f"| val loss {lv:.3f} | val acc {mv['accuracy']:.2f}% | val F1 {mv['f1_score']:.2f}")
            riwayat.append(catatan)
            if MODE_UJI and iterasi == 6 * epoch:
                break
        bersihkan_memori()
        print(f"  -- epoch {epoch} selesai, waktu berjalan {(time.time() - mulai) / 60:.1f} menit")
    durasi = time.time() - mulai
    if "val_loss" not in riwayat[-1]:
        nilai_validasi(riwayat[-1])                   # validasi pada iterasi terakhir
    akhir = {"iterasi": iterasi, "val_loss": riwayat[-1]["val_loss"],
             "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}
    del model, opt
    bersihkan_memori()
    print(f"  A0 checkpoint: iterasi {terbaik['iterasi']} (val loss terendah {terbaik['val_loss']:.4f}) | "
          f"A1 model akhir: iterasi {akhir['iterasi']} (val loss {akhir['val_loss']:.4f})")
    return terbaik, akhir, pd.DataFrame(riwayat), durasi


def gambar_kurva(riwayat, judul_gambar, path):
    val = riwayat.dropna(subset=["val_acc"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(riwayat["iterasi"], riwayat["train_acc"].rolling(10, min_periods=1).mean(), label="train")
    ax[0].plot(val["iterasi"], val["val_acc"], "o-", ms=3, label="validation")
    ax[0].set_title(f"{judul_gambar} — accuracy (%)", fontsize=9)
    ax[1].plot(riwayat["iterasi"], riwayat["train_loss"].rolling(10, min_periods=1).mean(), label="train")
    ax[1].plot(val["iterasi"], val["val_loss"], "o-", ms=3, label="validation")
    ax[1].set_title(f"{judul_gambar} — loss", fontsize=9)
    for a in ax:
        a.set_xlabel("Iterasi")
        a.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


# =============================================================================
# CNN FINE-TUNING — LANGKAH 3: Finalisasi batch normalization (sama dengan 03b/03c)
# =============================================================================
@torch.no_grad()
def finalisasi_bn(model, loader_train):
    bn = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bn:
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in bn:
        m.train()
    for x, _ in loader_train:
        model(x.to(DEVICE))
    model.eval()
    return model


# =============================================================================
# GAP FEATURE EXTRACTION (sama dengan 03b/03c)
# =============================================================================
@torch.no_grad()
def ekstrak_gap(model, loader):
    model.eval()
    fitur = []
    for x, _ in loader:
        f = model.forward_head(model.forward_features(x.to(DEVICE)), pre_logits=True)
        fitur.append(f.cpu().numpy())
    return np.concatenate(fitur)


# =============================================================================
# VISUALISASI — confusion matrix gaya Kaya (Fig. 5), sama dengan 03b/03c
# =============================================================================
def panel_cm_kaya(ax, cm_aktual_prediksi, judul_panel):
    cm = cm_aktual_prediksi.T                         # baris = prediksi, kolom = aktual
    total = cm.sum()
    benar = np.diag(cm)
    precision = np.divide(benar, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    recall = np.divide(benar, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    acc = benar.sum() / total
    p = lambda v: f"{v * 100:.1f}%"
    ax.set_xlim(0, 4)
    ax.set_ylim(4, 0)
    ax.set_aspect("equal")
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor="#bfe5bf" if i == j else "#f4bcbc",
                                   edgecolor="white", lw=2))
            ax.text(j + .5, i + .38, cm[i, j], ha="center", va="center", fontsize=11, fontweight="bold")
            ax.text(j + .5, i + .68, p(cm[i, j] / total), ha="center", va="center", fontsize=8)
    for k in range(3):
        ax.add_patch(Rectangle((3, k), 1, 1, facecolor="#efefef", edgecolor="white", lw=2))
        ax.text(3.5, k + .38, p(precision[k]), ha="center", va="center", fontsize=8, color="#2e9b2e")
        ax.text(3.5, k + .68, p(1 - precision[k]), ha="center", va="center", fontsize=8, color="#d62728")
        ax.add_patch(Rectangle((k, 3), 1, 1, facecolor="#efefef", edgecolor="white", lw=2))
        ax.text(k + .5, 3.38, p(recall[k]), ha="center", va="center", fontsize=8, color="#2e9b2e")
        ax.text(k + .5, 3.68, p(1 - recall[k]), ha="center", va="center", fontsize=8, color="#d62728")
    ax.add_patch(Rectangle((3, 3), 1, 1, facecolor="#d9d9d9", edgecolor="white", lw=2))
    ax.text(3.5, 3.38, p(acc), ha="center", va="center", fontsize=8, color="#2e9b2e", fontweight="bold")
    ax.text(3.5, 3.68, p(1 - acc), ha="center", va="center", fontsize=8, color="#d62728", fontweight="bold")
    ax.set_xticks([.5, 1.5, 2.5], KODE_LABEL)
    ax.set_yticks([.5, 1.5, 2.5], KODE_LABEL)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Output Class")
    ax.set_title(judul_panel, fontweight="bold")


def gambar_fig5(cms, judul_fig, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.4))
    for a, (bagian, cm) in zip(ax, cms.items()):
        panel_cm_kaya(a, cm, f"{bagian} Confusion Matrix")
    fig.suptitle(f"Confusion matrix {judul_fig} (1: walking, 3: shuffling, 6: standing)")
    plt.tight_layout(rect=(0, 0.02, 1, 0.97))
    plt.savefig(path, dpi=200)
    plt.close()


# =============================================================================
# PEMILIHAN KANDIDAT (aturan pemilihan 1 dan 2) — HANYA memakai metrik validasi
# =============================================================================
def kode_run(nama, b, c, d, seed):
    return f"{nama}_B{b}C{c}D{d}_seed{seed}"


def ringkas_kandidat(kandidat, nama):
    kol = ["val_acc", "val_recall", "val_precision", "val_f1", "val_loss"]
    g = kandidat.groupby(["B", "C", "D", "A"])
    ring = g[kol].mean().add_suffix("_rata2").join(g[kol].std(ddof=1).add_suffix("_sd"))
    ring["n_seed"] = g.size()
    ring["durasi_rata2_detik"] = g["durasi_detik"].mean()
    ring = ring.reset_index()
    ring["network"] = nama
    ring["jumlah_level1"] = ring[["B", "C", "D", "A"]].sum(axis=1)
    ring["f1_bulat12"] = ring["val_f1_rata2"].round(12)
    ring = ring.sort_values(["f1_bulat12", "jumlah_level1", "A", "B", "C", "D"],
                            ascending=[False, True, True, True, True, True]).reset_index(drop=True)
    ring["peringkat"] = np.arange(1, len(ring) + 1)
    ring["terpilih"] = np.where(ring["peringkat"] == 1, "ya", "")
    seri = int((ring["f1_bulat12"] == ring.loc[0, "f1_bulat12"]).sum())
    return ring, seri


def pilih_seed(kandidat, b, c, d, a):
    k = kandidat[(kandidat["B"] == b) & (kandidat["C"] == c) & (kandidat["D"] == d) & (kandidat["A"] == a)]
    k = k.sort_values(["val_loss", "seed"]).reset_index(drop=True)
    return int(k.loc[0, "seed"]), k


# =============================================================================
# MENJALANKAN PUTARAN 2 PER CNN
# =============================================================================
train = index[index["subset"] == "train"]
val = index[index["subset"] == "val"]
test = index[index["subset"] == "test"]
semua = index
if MODE_UJI:
    train = train.groupby("kelas").head(16)
    val, test, semua = val.head(24), test.head(24), index.head(24)

for nama in CNN_DIJALANKAN:
    cfg = ARSITEKTUR[nama]
    file_kandidat = FOLDER_HASIL / f"kandidat_{nama}.csv"
    if (FOLDER_HASIL / f"tabel_IV_{nama}.csv").exists():
        print(f"\n{nama} sudah selesai (tabel_IV_{nama}.csv ada). Hapus folder hasil untuk mengulang.")
        continue
    judul(f"{nama} — PUTARAN 2 (basis {cfg['solver']}, lr {cfg['lr']}; {len(KONFIGURASI)} konfigurasi x "
          f"{len(SEEDS_DIPAKAI)} seed x 2 jenis model)")

    model_kosong = timm.create_model(cfg["timm"], pretrained=False)
    data_cfg = timm.data.resolve_model_data_config(model_kosong)
    _, H, W = data_cfg["input_size"]
    del model_kosong
    transform = transforms.Compose([
        transforms.Resize((H, W)),
        transforms.ToTensor(),
        transforms.Normalize(data_cfg["mean"], data_cfg["std"]),
    ])
    transform_awal = transforms.Compose([transforms.Resize((H, W)), transforms.ToTensor()])
    normalisasi = transforms.Normalize(data_cfg["mean"], data_cfg["std"])
    print(f"Ukuran input: {H} x {W}")
    loader_train_eval = buat_loader(train, transform)        # tanpa augmentasi, untuk finalisasi BN
    loader_val = buat_loader(val, transform)

    kandidat = pd.read_csv(file_kandidat) if file_kandidat.exists() else pd.DataFrame()
    run_pertama_sesi = None

    # ----- a dan b. Pelatihan, finalisasi BN kedua state, metrik validasi -----
    for b, c, d in KONFIGURASI:
        for seed in SEEDS_DIPAKAI:
            kode = kode_run(nama, b, c, d, seed)
            path_a = {a: FOLDER_MODEL / f"{kode}_A{a}.pt" for a in (0, 1)}
            if len(kandidat) and (kandidat["kode_run"] == kode).sum() == 2 and all(p.exists() for p in path_a.values()):
                print(f"\n[B{b} C{c} D{d} | seed {seed}] sudah ada, dilewati")
                continue
            if run_pertama_sesi is None:
                run_pertama_sesi = kode
            print(f"\n[B{b} C{c} D{d} | seed {seed}] {LABEL_B[b]} | {LABEL_C[c]} | shuffle {LABEL_D[d]}")
            terbaik, akhir, riwayat, durasi = latih(cfg, b, c, d, seed, train, transform,
                                                    transform_awal, normalisasi, loader_val)
            riwayat.to_csv(FOLDER_HASIL / f"riwayat_{kode}.csv", index=False)
            gambar_kurva(riwayat, f"{nama} B{b}C{c}D{d} seed {seed}", FOLDER_GAMBAR / f"kurva_{kode}.png")
            print(f"  Waktu pelatihan: {durasi / 60:.1f} menit")

            baris_baru = []
            for a, st in ((0, terbaik), (1, akhir)):
                model = timm.create_model(cfg["timm"], pretrained=False, num_classes=3).to(DEVICE)
                model.load_state_dict(st["state"])
                finalisasi_bn(model, loader_train_eval)
                torch.save(model.state_dict(), path_a[a])
                yv, pv, lv = prediksi(model, loader_val)
                _, mv = hitung_metrik(yv, pv.argmax(1))
                baris_baru.append({
                    "kode_run": kode, "kode_kandidat": f"{kode}_A{a}", "network": nama,
                    "solver": cfg["solver"], "learn_rate": cfg["lr"], "B": b, "C": c, "D": d, "A": a,
                    "seed": seed, "iterasi_terpakai": st["iterasi"], "val_loss_sebelum_bn": st["val_loss"],
                    "val_loss": lv, "val_acc": mv["accuracy"], "val_recall": mv["macro_recall"],
                    "val_precision": mv["macro_precision"], "val_f1": mv["f1_score"], "durasi_detik": durasi})
                print(f"  VALIDASI A{a} ({LABEL_A[a]}, setelah finalisasi BN): loss {lv:.4f} | "
                      f"acc {mv['accuracy']:.2f} | recall {mv['macro_recall']:.2f} | "
                      f"precision {mv['macro_precision']:.2f} | F1 {mv['f1_score']:.2f}")
                del model
                bersihkan_memori()
            del terbaik, akhir

            # Pemeriksaan keterulangan (B0, C0, D0, A0) terhadap putaran 1 -> berhenti bila berbeda
            if (b, c, d) == (0, 0, 0):
                if MODE_UJI:
                    print("  Pemeriksaan keterulangan terhadap putaran 1: dilewati (MODE_UJI)")
                else:
                    ref_loss, ref_f1, dec = P1_ACUAN[nama][seed]
                    r0 = baris_baru[0]
                    # Toleransi = selisih pembulatan angka log saja: nilai baru dibulatkan dengan
                    # format yang sama seperti log putaran 1, lalu harus SAMA PERSIS.
                    loss_baru, loss_ref = f"{r0['val_loss']:.4f}", f"{ref_loss:.4f}"
                    f1_baru, f1_ref = f"{r0['val_f1']:.{dec}f}", f"{ref_f1:.{dec}f}"
                    ok = loss_baru == loss_ref and f1_baru == f1_ref
                    print(f"  Pemeriksaan keterulangan A0 vs putaran 1 (dibulatkan seperti log): "
                          f"val loss {loss_baru} vs {loss_ref} | val F1 {f1_baru} vs {f1_ref} "
                          f"-> {'SAMA' if ok else 'BERBEDA'}")
                    if not ok:
                        raise SystemExit("BERHENTI: (B0,C0,D0,A0) tidak sama dengan putaran 1. "
                                         "Bawa log ini ke chat metodologi; jangan mengubah toleransi.")

            if len(kandidat):
                kandidat = kandidat[kandidat["kode_run"] != kode]
            kandidat = pd.concat([kandidat, pd.DataFrame(baris_baru)], ignore_index=True)
            kandidat.to_csv(file_kandidat, index=False)

    # ----- Tabel kandidat (HANYA validasi) -----
    kode_semua = [kode_run(nama, b, c, d, s) for b, c, d in KONFIGURASI for s in SEEDS_DIPAKAI]
    kandidat = kandidat[kandidat["kode_run"].isin(kode_semua)].reset_index(drop=True)
    assert len(kandidat) == 2 * len(kode_semua), "Ada pelatihan yang belum selesai."
    judul(f"{nama} — TABEL KANDIDAT PER PELATIHAN (metrik VALIDATION, tanpa test)")
    pd.set_option("display.width", 250)
    kol_tampil = ["B", "C", "D", "A", "seed", "iterasi_terpakai", "val_loss", "val_acc", "val_recall",
                  "val_precision", "val_f1", "durasi_detik"]
    print(kandidat[kol_tampil].round(4).to_string(index=False))

    # ----- c. Pemilihan -----
    ring, n_seri = ringkas_kandidat(kandidat, nama)
    assert (ring["n_seed"] == len(SEEDS_DIPAKAI)).all()
    ring.to_csv(FOLDER_HASIL / f"kandidat_ringkas_{nama}.csv", index=False)
    judul(f"{nama} — RINGKASAN KANDIDAT (rata-rata ± SD {len(SEEDS_DIPAKAI)} seed, VALIDATION)")
    sd0 = lambda s: s.fillna(0)
    tampil = pd.DataFrame({
        "peringkat": ring["peringkat"], "B": ring["B"], "C": ring["C"], "D": ring["D"], "A": ring["A"],
        "val_acc": [f"{a:.2f} ± {b:.2f}" for a, b in zip(ring["val_acc_rata2"], sd0(ring["val_acc_sd"]))],
        "val_f1": [f"{a:.2f} ± {b:.2f}" for a, b in zip(ring["val_f1_rata2"], sd0(ring["val_f1_sd"]))],
        "val_loss": [f"{a:.4f} ± {b:.4f}" for a, b in zip(ring["val_loss_rata2"], sd0(ring["val_loss_sd"]))],
        "waktu_rata2": [teks_waktu(t) for t in ring["durasi_rata2_detik"]],
        "putaran1": np.where(ring["jumlah_level1"] == 0, "ya", ""),
        "terpilih": ring["terpilih"]})
    print(tampil.to_string(index=False))
    b_t, c_t, d_t, a_t = (int(ring.loc[0, k]) for k in ("B", "C", "D", "A"))
    if n_seri > 1:
        print(f"\nCatatan: {n_seri} kandidat seri pada rata-rata F1 validasi (12 desimal); aturan seri dipakai "
              f"(faktor berlevel 1 paling sedikit -> level 0 didahulukan pada A, B, C, D).")
    seed_t, kand_t = pilih_seed(kandidat, b_t, c_t, d_t, a_t)
    print(f"\nKandidat terpilih: B{b_t} ({LABEL_B[b_t]}), C{c_t} ({LABEL_C[c_t]}), D{d_t} (shuffle {LABEL_D[d_t]}), "
          f"A{a_t} ({LABEL_A[a_t]}) | rata-rata F1 validasi {ring.loc[0, 'val_f1_rata2']:.2f}")
    print("Val loss tiap seed pada kandidat terpilih:",
          ", ".join(f"seed {int(s)} = {v:.4f}" for s, v in zip(kand_t["seed"], kand_t["val_loss"])))
    print(f"Model terpilih (v5 final): seed {seed_t} (val loss terendah)")
    kode_t = kode_run(nama, b_t, c_t, d_t, seed_t)
    baris_t = kandidat[kandidat["kode_kandidat"] == f"{kode_t}_A{a_t}"].iloc[0]

    # ----- d. Evaluasi model terpilih (TEST dihitung di sini, SEKALI) -----
    judul(f"{nama} — EVALUASI MODEL v5 FINAL (B{b_t} C{c_t} D{d_t} A{a_t}, seed {seed_t})")
    model = timm.create_model(cfg["timm"], pretrained=False, num_classes=3).to(DEVICE)
    model.load_state_dict(torch.load(FOLDER_MODEL / f"{kode_t}_A{a_t}.pt", map_location=DEVICE))
    BAGIAN = {"Training": train, "Validation": val, "Test": test}
    cms, metrik, prediksi_simpan = {}, {}, []
    for bg, t in BAGIAN.items():
        y, pb, lb = prediksi(model, buat_loader(t, transform))
        cms[bg], metrik[bg] = hitung_metrik(y, pb.argmax(1))
        metrik[bg]["loss"] = lb
        prediksi_simpan.append(pd.DataFrame({
            "segmen_id": t["segmen_id"].values, "subset": bg,
            "aktual": [KELAS[i] for i in y], "prediksi": [KELAS[i] for i in pb.argmax(1)],
            **{f"prob_{k}": pb[:, i] for i, k in enumerate(KELAS)}}))
    assert np.isclose(metrik["Validation"]["f1_score"], baris_t["val_f1"], atol=1e-6)
    assert np.isclose(metrik["Validation"]["loss"], baris_t["val_loss"], atol=1e-4)
    print("Pemeriksaan: metrik validasi model yang dimuat ulang = tabel kandidat (OK)")
    for bg in BAGIAN:
        m = metrik[bg]
        print(f"  {bg:<10}: acc {m['accuracy']:.2f} | recall {m['macro_recall']:.2f} | "
              f"precision {m['macro_precision']:.2f} | F1 {m['f1_score']:.2f}")
    print("Confusion matrix test (baris = aktual, kolom = prediksi):")
    print(pd.DataFrame(cms["Test"], index=KELAS, columns=KELAS))
    pd.concat(prediksi_simpan).to_csv(FOLDER_HASIL / f"prediksi_{nama}_v5final.csv", index=False)
    pd.concat([pd.DataFrame(cm, index=KELAS, columns=KELAS).rename_axis("aktual").reset_index()
               .assign(subset=bg) for bg, cm in cms.items()]).to_csv(FOLDER_HASIL / f"cm_{nama}_v5final.csv", index=False)

    # ----- e. Fig. 5, fitur GAP, model -----
    gambar_fig5(cms, f"{nama} v5 final ({cfg['solver']}, lr {cfg['lr']}, B{b_t}C{c_t}D{d_t}A{a_t}, seed {seed_t})",
                FOLDER_GAMBAR / f"fig5_cm_{nama}_v5final.png")
    fitur = ekstrak_gap(model, buat_loader(semua, transform))
    np.save(FOLDER_GAP / f"gap_{nama}_v5final.npy", fitur)
    semua[["segmen_id", "kelas", "subset"]].to_csv(FOLDER_GAP / "gap_index.csv", index=False)
    print(f"Fitur GAP: {fitur.shape[0]} citra x {fitur.shape[1]} fitur -> fitur_gap_v5final/gap_{nama}_v5final.npy")
    del model
    bersihkan_memori()

    shutil.copy2(FOLDER_MODEL / f"{kode_t}_A{a_t}.pt", FOLDER_MODEL / f"{nama}_v5final.pt")
    if HAPUS_MODEL_TIDAK_TERPILIH:
        terhapus = 0
        for p in FOLDER_MODEL.glob(f"{nama}_B*_seed*_A*.pt"):
            p.unlink()
            terhapus += 1
        print(f"Model sementara dihapus: {terhapus} file (model final: model_v5r2/{nama}_v5final.pt)")

    # ----- Tabel per CNN (digabung oleh 03_4_gabung_cnn_final) -----
    dur_cfg = kandidat[(kandidat["B"] == b_t) & (kandidat["C"] == c_t) & (kandidat["D"] == d_t)
                       & (kandidat["A"] == 0)]["durasi_detik"].mean()
    k = KAYA_TABEL_III_IV[nama]
    v3_2, v3_3, v3_4 = V3_TABEL_II[nama], V3_TABEL_III[nama], V3_TABEL_IV[nama]
    p1_2, p1_3, p1_4 = P1_TABEL_II[nama], P1_TABEL_III[nama], P1_TABEL_IV[nama]
    t2 = pd.DataFrame([{
        "network": nama, "solver": cfg["solver"], "learn_rate": cfg["lr"],
        "B": b_t, "C": c_t, "D": d_t, "A": a_t,
        "lr_head": LABEL_B[b_t], "augmentasi": LABEL_C[c_t], "shuffle": LABEL_D[d_t], "model": LABEL_A[a_t],
        "seed_terpilih": seed_t, "iterasi_terpakai": int(baris_t["iterasi_terpakai"]),
        "training_time_rata2_konfigurasi": teks_waktu(dur_cfg),
        "Kaya_solver": SOLVER_KAYA, "Kaya_learn_rate": cfg["lr_kaya"], "Kaya_training_time": KAYA_TABEL_II[nama],
        "v3_solver": v3_2[0], "v3_learn_rate": v3_2[1], "v3_training_time_rata2": v3_2[2],
        "p1_solver": p1_2[0], "p1_learn_rate": p1_2[1], "p1_training_time_rata2": p1_2[3],
        "training_time_model_terpilih": teks_waktu(baris_t["durasi_detik"]),
        "durasi_detik_model_terpilih": round(baris_t["durasi_detik"], 1),
        "pelatihan_pertama_sesi": "ya" if kode_t == run_pertama_sesi else ""}])
    t3 = pd.DataFrame([{
        "network": nama, "train_acc": metrik["Training"]["accuracy"],
        "val_acc": metrik["Validation"]["accuracy"], "test_acc": metrik["Test"]["accuracy"],
        "Kaya_train": k[0], "Kaya_val": k[1], "Kaya_test": k[2],
        "v3_train": v3_3[0], "v3_val": v3_3[1], "v3_test": v3_3[2],
        "p1_train": p1_3[0], "p1_val": p1_3[1], "p1_test": p1_3[2]}]).round(2)
    t4 = pd.DataFrame([{
        "network": nama, "test_acc": metrik["Test"]["accuracy"], "test_recall": metrik["Test"]["macro_recall"],
        "test_precision": metrik["Test"]["macro_precision"], "test_f1": metrik["Test"]["f1_score"],
        "Kaya_acc": k[2], "Kaya_recall": k[3], "Kaya_precision": k[4], "Kaya_f1": k[5],
        "v3_acc": v3_4[0], "v3_recall": v3_4[1], "v3_precision": v3_4[2], "v3_f1": v3_4[3],
        "p1_acc": p1_4[0], "p1_recall": p1_4[1], "p1_precision": p1_4[2], "p1_f1": p1_4[3]}]).round(2)
    t2.to_csv(FOLDER_HASIL / f"tabel_II_{nama}.csv", index=False)
    t3.to_csv(FOLDER_HASIL / f"tabel_III_{nama}.csv", index=False)
    t4.to_csv(FOLDER_HASIL / f"tabel_IV_{nama}.csv", index=False)
    with open(FOLDER_HASIL / f"terpilih_{nama}.json", "w") as f:
        json.dump({"network": nama, "solver": cfg["solver"], "learn_rate": cfg["lr"],
                   "B": b_t, "C": c_t, "D": d_t, "A": a_t, "seed": seed_t,
                   "jumlah_kandidat_seri": n_seri, "mode_uji": MODE_UJI,
                   "torch": torch.__version__, "timm": timm.__version__}, f, indent=2)

    judul(f"{nama} — BARIS TABEL II, III, IV (padanan Kaya; pembanding Kaya, v3, v5 putaran 1)")
    print("Table II :"); print(t2.drop(columns=["durasi_detik_model_terpilih"]).to_string(index=False))
    print("\nTable III:"); print(t3.to_string(index=False))
    print("\nTable IV :"); print(t4.to_string(index=False))

if MODE_UJI:
    print("\nUji coba selesai tanpa error. Hasil uji ada di folder uji_03d/ dan TIDAK dipakai.")
    print("Ubah MODE_UJI = False, lalu Save Version -> Save & Run All untuk putaran 2 penuh.")

# =============================================================================
# MENGEMAS HASIL UNTUK DIUNDUH -> hasil_03d_<CNN>.zip
# =============================================================================
judul("MENGEMAS HASIL")
nama_zip = f"hasil_03d_{'_'.join(CNN_DIJALANKAN)}{'_uji' if MODE_UJI else ''}"
print(f"Tersimpan: /kaggle/working/{nama_zip}.zip")
sys.stdout.flush()
folder_zip = Path("/tmp/hasil_03d")
if folder_zip.exists():
    shutil.rmtree(folder_zip)
for nama_folder in ["hasil_cnn_v5r2", "fitur_gap_v5final", "gambar_v5r2", "log", "model_v5r2"]:
    shutil.copytree(FOLDER_KERJA / nama_folder, folder_zip / nama_folder)
shutil.make_archive(str(FOLDER_PROYEK / nama_zip), "zip", folder_zip)
shutil.rmtree(folder_zip)
sys.stdout = sys.stdout.terminal
print(f"Ukuran zip: {(FOLDER_PROYEK / (nama_zip + '.zip')).stat().st_size / 2 ** 20:.0f} MB")
