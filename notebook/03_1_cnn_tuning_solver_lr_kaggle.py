# =============================================================================
# 03_1 — CNN FINE-TUNING: TUNING SOLVER DAN LEARNING RATE (PUTARAN 1)
# Dijalankan di Kaggle (GPU Tesla T4), satu CNN per sesi.
#
# Mengikuti Kaya (2025):
#   - CNN pretrained ImageNet: ResNet18, Xception, ResNet50
#   - Epoch 10, batch size 16, validasi setiap 20 iterasi
#   - Tuning solver dan learning rate (Kaya, Subbab III.B)
#
# Tidak ditulis Kaya (mengikuti nilai bawaan MATLAB):
#   momentum 0,9; L2 regularization 0,0001 (dikenakan pada semua parameter);
#   data train diacak sekali sebelum pelatihan; tanpa augmentasi; model yang
#   disimpan = checkpoint dengan validation loss terendah; statistik batch
#   normalization dihitung ulang dari data train setelah pelatihan.
#   adam: beta1 0,9; beta2 0,999; epsilon 1e-8.
#
# Kandidat:
#   solver {sgdm, adam} x learning rate {0,01; 0,001; 0,0001} = 6 konfigurasi,
#   masing-masing diulang dengan seed 42, 43, 44 (18 pelatihan per CNN).
#
# Aturan pemilihan (hanya memakai data validasi):
#   1. Konfigurasi terpilih = rata-rata F1-score validasi 3 seed tertinggi.
#      Jika seri: konfigurasi Kaya, lalu sgdm, lalu learning rate lebih besar.
#   2. Dari konfigurasi terpilih, dipakai seed dengan validation loss terendah.
#   3. Data test dihitung sekali setelah pemilihan selesai.
#
# Output di Kaggle : hasil_cnn_v5/, gambar_v5/, fitur_gap_v5/, model_v5/,
#                    log/03c_output_<CNN>.txt
# Setelah diunduh  : dipindah ke cnn_putaran1/ (hasil, gambar, fitur_gap, model);
#                    label versi pada nama folder dan file dihapus.
# Lanjutan: hasil ketiga CNN digabung di 03_2_gabung_tuning_solver_lr.
# =============================================================================

# =============================================================================
# PERSIAPAN
# MODE_UJI = True  : uji coba singkat untuk memastikan kode berjalan (tidak dipakai)
# MODE_UJI = False : tuning penuh (hasil yang dilaporkan)
# CNN_DIJALANKAN   : CNN yang dilatih pada sesi ini
# =============================================================================
MODE_UJI = False
CNN_DIJALANKAN = ["ResNet50"]                      # "ResNet18", "Xception", atau "ResNet50"
HAPUS_MODEL_TIDAK_TERPILIH = True                    # hanya model terpilih yang disimpan

SEEDS = [42, 43, 44]
SOLVER_KANDIDAT = ["sgdm", "adam"]
LR_KANDIDAT = [0.01, 0.001, 0.0001]

import gc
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
FOLDER_KERJA = FOLDER_PROYEK / "uji_03c" if MODE_UJI else FOLDER_PROYEK
FOLDER_MODEL = FOLDER_KERJA / "model_v5"
FOLDER_HASIL = FOLDER_KERJA / "hasil_cnn_v5"
FOLDER_GAP = FOLDER_KERJA / "fitur_gap_v5"
FOLDER_GAMBAR = FOLDER_KERJA / "gambar_v5"
FOLDER_LOG = FOLDER_KERJA / "log"
for f in [FOLDER_MODEL, FOLDER_HASIL, FOLDER_GAP, FOLDER_GAMBAR, FOLDER_LOG]:
    f.mkdir(parents=True, exist_ok=True)

KELAS = ["walking", "shuffling", "standing"]       # urutan kelas sama seperti Kaya (2025)
KODE_LABEL = ["1", "3", "6"]                        # kode label HAR70+ untuk sumbu confusion matrix

# --- Pengaturan dari Kaya (2025), Subbab III.B dan Table II (sama dengan 03b)
EPOCH = 10
BATCH_SIZE = 16
VALIDASI_SETIAP = 20                                # iterasi
ARSITEKTUR = {
    "ResNet18": {"timm": "resnet18.tv_in1k", "lr_kaya": 0.01},
    "Xception": {"timm": "legacy_xception.tf_in1k", "lr_kaya": 0.01},
    "ResNet50": {"timm": "resnet50.tv_in1k", "lr_kaya": 0.001},
}
SOLVER_KAYA = "sgdm"                                # Kaya Table II: ketiga CNN memakai sgdm

# --- Nilai bawaan MATLAB trainingOptions (tidak ditulis Kaya, sama dengan 03b)
MOMENTUM = 0.9
L2 = 1e-4
ADAM_BETAS = (0.9, 0.999)                           # GradientDecayFactor, SquaredGradientDecayFactor
ADAM_EPS = 1e-8

# --- Hasil Kaya (2025) sebagai pembanding
KAYA_TABEL_II = {"ResNet18": "3 min 18 sec", "Xception": "9 min 48 sec", "ResNet50": "10 min 41 sec"}
KAYA_TABEL_III_IV = {  # train acc, val acc, test acc, recall, precision, F1
    "ResNet18": (99.00, 88.00, 90.80, 85.90, 88.90, 87.37),
    "Xception": (100.00, 87.50, 90.80, 87.20, 87.20, 87.20),
    "ResNet50": (100.00, 86.60, 89.10, 83.77, 85.60, 84.67),
}

# --- Hasil v3 (03b, HASIL_UTAMA = val_loss_terendah), disalin dari log/03b_output.txt
V3_TABEL_II = {  # solver, learning rate, waktu latih rata-rata 3 seed
    "ResNet18": ("sgdm", 0.01, "2 min 43 sec"),
    "Xception": ("sgdm", 0.01, "11 min 29 sec"),
    "ResNet50": ("sgdm", 0.001, "4 min 45 sec"),
}
V3_TABEL_III = {  # seed terpilih, train acc, val acc, test acc
    "ResNet18": (42, 90.78, 88.37, 88.30),
    "Xception": (42, 92.75, 89.75, 89.14),
    "ResNet50": (43, 95.84, 89.75, 88.02),
}
V3_TABEL_IV = {  # test acc, recall, precision, F1
    "ResNet18": (88.30, 84.03, 84.36, 84.19),
    "Xception": (89.14, 84.95, 85.66, 85.30),
    "ResNet50": (88.02, 83.28, 84.04, 83.66),
}
V3_VAL_LOSS = {  # val loss setelah finalisasi BN per seed (hanya untuk pemeriksaan keterulangan)
    "ResNet18": {42: 0.2302, 43: 0.2486, 44: 0.2487},
    "Xception": {42: 0.2324, 43: 0.2487, 44: 0.2515},
    "ResNet50": {42: 0.2674, 43: 0.2443, 44: 0.2532},
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True          # agar hasil dapat diulang
torch.backends.cudnn.benchmark = False

for nama in CNN_DIJALANKAN:
    assert nama in ARSITEKTUR, f"Nama CNN tidak dikenal: {nama}"

if MODE_UJI:
    KONFIGURASI = [("sgdm", 0.01), ("adam", 0.001)]
    SEEDS_DIPAKAI = SEEDS[:1]
else:
    KONFIGURASI = [(s, lr) for s in SOLVER_KANDIDAT for lr in LR_KANDIDAT]
    SEEDS_DIPAKAI = SEEDS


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
NAMA_LOG = f"03c_output_{'_'.join(CNN_DIJALANKAN)}{'_uji' if MODE_UJI else ''}.txt"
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
print("Konfigurasi   :", KONFIGURASI)
print("Seed          :", SEEDS_DIPAKAI)
print("Perangkat     :", DEVICE)
if DEVICE == "cuda":
    print("GPU           :", torch.cuda.get_device_name(0),
          f"({torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f} GB)")
else:
    print("PERINGATAN: GPU tidak aktif. Atur Accelerator ke GPU T4 x2.")
print("PyTorch       :", torch.__version__, "| timm:", timm.__version__)
print("Folder data   :", FOLDER_DATA)
print("Catatan L2    : weight_decay = 1e-4 dikenakan pada SEMUA parameter, termasuk bias dan")
print("                parameter BN (sama dengan 03b). Bawaan MATLAB: BiasL2Factor = 0 untuk")
print("                bias. Tidak diubah, sesuai keputusan chat metodologi 14 Nov 2026.")
print("Catatan adam  : torch.optim.Adam(betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4);")
print("                weight_decay pada torch Adam = L2 yang ditambahkan ke gradien, sama")
print("                dengan L2Regularization MATLAB (bukan AdamW).")
index = pd.read_csv(FOLDER_DATA / "scalogram_index.csv")
index["y"] = index["kelas"].map({k: i for i, k in enumerate(KELAS)})
print(pd.crosstab(index["kelas"], index["subset"]).loc[KELAS, ["train", "val", "test"]])


# =============================================================================
# CNN FINE-TUNING — LANGKAH 1: Membaca citra scalogram (sama dengan 03b)
# Citra 263 x 350 diubah ke ukuran input bawaan arsitektur (224 x 224 ResNet,
# 299 x 299 Xception) lalu dinormalisasi sesuai bobot pretrained. Tanpa augmentasi.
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


def buat_loader(tabel, transform, buang_sisa=False):
    # shuffle=False: urutan data mengikuti tabel. Untuk data train, tabel sudah
    # diacak SEKALI sebelum pelatihan (Shuffle "once" pada MATLAB).
    return DataLoader(DatasetScalogram(tabel, transform), batch_size=BATCH_SIZE,
                      shuffle=False, drop_last=buang_sisa, num_workers=2,
                      pin_memory=(DEVICE == "cuda"))


# =============================================================================
# EVALUATION — fungsi metrik (sama dengan 03b)
#   F1-score = 2 x P x R / (P + R) dari macro precision dan macro recall
#   (rumus Kaya, 2025, Persamaan 5) -> METRIK UTAMA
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
# CNN FINE-TUNING — LANGKAH 2: Melatih satu konfigurasi dan satu seed
# Sama dengan latih() pada 03b; perbedaannya hanya solver dan learning rate
# yang kini menjadi masukan (tuning).
# 1. CNN pretrained ImageNet dimuat, lapisan klasifikasi diganti 3 kelas.
# 2. Data train diacak sekali (seed), lalu dilatih 10 epoch.
# 3. Setiap 20 iterasi dan di akhir pelatihan model dinilai pada validation.
#    Model dengan VALIDATION LOSS TERENDAH yang disimpan (OutputNetwork "auto").
# =============================================================================
def buat_optimizer(model, solver, lr):
    if solver == "sgdm":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, weight_decay=L2)
    if solver == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=L2)
    raise ValueError(f"Solver tidak dikenal: {solver}")


def latih(cfg, solver, lr, seed, train, transform, loader_val):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_acak = train.sample(frac=1, random_state=seed)          # Shuffle "once"
    loader_train = buat_loader(train_acak, transform, buang_sisa=True)

    model = timm.create_model(cfg["timm"], pretrained=True, num_classes=3).to(DEVICE)
    opt = buat_optimizer(model, solver, lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    riwayat, iterasi = [], 0
    terbaik = {"val_loss": float("inf"), "iterasi": 0, "state": None}
    epoch_total = 1 if MODE_UJI else EPOCH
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

    for epoch in range(1, epoch_total + 1):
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
            if MODE_UJI and iterasi == 6:
                break
        bersihkan_memori()
        print(f"  -- epoch {epoch} selesai, waktu berjalan {(time.time() - mulai) / 60:.1f} menit")
    durasi = time.time() - mulai
    if "val_loss" not in riwayat[-1]:
        nilai_validasi(riwayat[-1])                   # validasi pada iterasi terakhir
    del model, opt
    bersihkan_memori()
    print(f"  Model dipakai: iterasi {terbaik['iterasi']} (val loss terendah {terbaik['val_loss']:.4f})")
    return terbaik, pd.DataFrame(riwayat), durasi


def gambar_kurva(riwayat, judul_gambar, path):
    val = riwayat.dropna(subset=["val_acc"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(riwayat["iterasi"], riwayat["train_acc"].rolling(10, min_periods=1).mean(), label="train")
    ax[0].plot(val["iterasi"], val["val_acc"], "o-", ms=3, label="validation")
    ax[0].set_title(f"{judul_gambar} — accuracy (%)")
    ax[1].plot(riwayat["iterasi"], riwayat["train_loss"].rolling(10, min_periods=1).mean(), label="train")
    ax[1].plot(val["iterasi"], val["val_loss"], "o-", ms=3, label="validation")
    ax[1].set_title(f"{judul_gambar} — loss")
    for a in ax:
        a.set_xlabel("Iterasi")
        a.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


# =============================================================================
# CNN FINE-TUNING — LANGKAH 3: Finalisasi batch normalization (sama dengan 03b)
# (BatchNormalizationStatistics "population" pada MATLAB): statistik BN dihitung
# ulang dari seluruh data train tanpa mengubah bobot.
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
# GAP FEATURE EXTRACTION — keluaran Global Average Pooling (sama dengan 03b)
# 512 angka (ResNet18) atau 2.048 angka (Xception, ResNet50) per citra.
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
# VISUALISASI — confusion matrix gaya Kaya (Fig. 5), sama dengan 03b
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
# PEMILIHAN KONFIGURASI (aturan pemilihan 1 dan 2) — HANYA memakai metrik validasi
# =============================================================================
def ringkas_tuning(tuning, nama):
    """Rata-rata dan SD metrik validasi per konfigurasi, lalu diberi peringkat."""
    kol = ["val_acc", "val_recall", "val_precision", "val_f1", "val_loss"]
    g = tuning.groupby(["solver", "learn_rate"])
    ring = g[kol].mean().add_suffix("_rata2").join(g[kol].std(ddof=1).add_suffix("_sd"))
    ring["n_seed"] = g.size()
    ring["durasi_rata2_detik"] = g["durasi_detik"].mean()
    ring = ring.reset_index()
    ring["network"] = nama
    ring["konfigurasi_kaya"] = (ring["solver"] == SOLVER_KAYA) & np.isclose(ring["learn_rate"],
                                                                              ARSITEKTUR[nama]["lr_kaya"])
    ring["sgdm"] = ring["solver"] == "sgdm"
    ring["f1_bulat12"] = ring["val_f1_rata2"].round(12)
    ring = ring.sort_values(["f1_bulat12", "konfigurasi_kaya", "sgdm", "learn_rate"],
                            ascending=[False, False, False, False]).reset_index(drop=True)
    ring["peringkat"] = np.arange(1, len(ring) + 1)
    ring["terpilih"] = np.where(ring["peringkat"] == 1, "ya", "")
    seri = (ring["f1_bulat12"] == ring.loc[0, "f1_bulat12"]).sum()
    return ring.drop(columns=["sgdm"]), int(seri)


def pilih_seed(tuning, solver, lr):
    kandidat = tuning[(tuning["solver"] == solver) & np.isclose(tuning["learn_rate"], lr)]
    kandidat = kandidat.sort_values(["val_loss", "seed"]).reset_index(drop=True)
    return int(kandidat.loc[0, "seed"]), kandidat


def kode_run(nama, solver, lr, seed):
    return f"{nama}_{solver}_lr{lr}_seed{seed}"


# =============================================================================
# MENJALANKAN TUNING PER CNN
#   a. Melatih 6 konfigurasi x 3 seed, finalisasi BN, simpan model sementara
#   b. Metrik VALIDATION tiap pelatihan (tanpa test)
#   c. Memilih konfigurasi dan seed (aturan pemilihan 1 dan 2)
#   d. Evaluasi train / validation / test SEKALI untuk model terpilih
#   e. Fig. 5, prediksi, fitur GAP, tabel per CNN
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
    file_tuning = FOLDER_HASIL / f"tuning_{nama}.csv"
    if (FOLDER_HASIL / f"tabel_IV_{nama}.csv").exists():
        print(f"\n{nama} sudah selesai (tabel_IV_{nama}.csv ada). Hapus folder hasil untuk mengulang.")
        continue
    judul(f"{nama} — TUNING solver x learning rate ({len(KONFIGURASI)} konfigurasi x "
          f"{len(SEEDS_DIPAKAI)} seed)")

    model_kosong = timm.create_model(cfg["timm"], pretrained=False)
    data_cfg = timm.data.resolve_model_data_config(model_kosong)
    _, H, W = data_cfg["input_size"]
    del model_kosong
    transform = transforms.Compose([
        transforms.Resize((H, W)),
        transforms.ToTensor(),
        transforms.Normalize(data_cfg["mean"], data_cfg["std"]),
    ])
    print(f"Ukuran input: {H} x {W}")
    loader_train_eval = buat_loader(train, transform)        # urutan tetap, untuk finalisasi BN
    loader_val = buat_loader(val, transform)

    tuning = pd.read_csv(file_tuning) if file_tuning.exists() else pd.DataFrame()

    # ----- a dan b. Pelatihan dan metrik validasi -----
    for solver, lr in KONFIGURASI:
        for seed in SEEDS_DIPAKAI:
            kode = kode_run(nama, solver, lr, seed)
            path_model = FOLDER_MODEL / f"{kode}.pt"
            if len(tuning) and (tuning["kode"] == kode).any() and path_model.exists():
                print(f"\n[{solver} | lr {lr} | seed {seed}] sudah ada, dilewati")
                continue
            print(f"\n[{solver} | lr {lr} | seed {seed}]")
            terbaik, riwayat, durasi = latih(cfg, solver, lr, seed, train, transform, loader_val)
            riwayat.to_csv(FOLDER_HASIL / f"riwayat_{kode}.csv", index=False)
            gambar_kurva(riwayat, f"{nama} {solver} lr {lr} seed {seed}",
                         FOLDER_GAMBAR / f"kurva_{kode}.png")
            print(f"  Waktu pelatihan: {durasi / 60:.1f} menit")

            model = timm.create_model(cfg["timm"], pretrained=False, num_classes=3).to(DEVICE)
            model.load_state_dict(terbaik["state"])
            finalisasi_bn(model, loader_train_eval)
            torch.save(model.state_dict(), path_model)

            yv, pv, lv = prediksi(model, loader_val)
            _, mv = hitung_metrik(yv, pv.argmax(1))
            baris = {"kode": kode, "network": nama, "solver": solver, "learn_rate": lr, "seed": seed,
                     "iterasi_terpakai": terbaik["iterasi"], "val_loss_checkpoint": terbaik["val_loss"],
                     "val_loss": lv, "val_acc": mv["accuracy"], "val_recall": mv["macro_recall"],
                     "val_precision": mv["macro_precision"], "val_f1": mv["f1_score"],
                     "durasi_detik": durasi}
            if len(tuning):
                tuning = tuning[tuning["kode"] != kode]
            tuning = pd.concat([tuning, pd.DataFrame([baris])], ignore_index=True)
            tuning.to_csv(file_tuning, index=False)
            print(f"  VALIDASI (setelah finalisasi BN): loss {lv:.4f} | acc {mv['accuracy']:.2f} | "
                  f"recall {mv['macro_recall']:.2f} | precision {mv['macro_precision']:.2f} | "
                  f"F1 {mv['f1_score']:.2f}")
            del model, terbaik
            bersihkan_memori()

    # ----- Tabel tuning (HANYA validasi) -----
    tuning = tuning[tuning["kode"].isin([kode_run(nama, s, l, d) for s, l in KONFIGURASI
                                         for d in SEEDS_DIPAKAI])].reset_index(drop=True)
    assert len(tuning) == len(KONFIGURASI) * len(SEEDS_DIPAKAI), "Ada pelatihan yang belum selesai."
    judul(f"{nama} — TABEL TUNING (metrik VALIDATION, tanpa test)")
    pd.set_option("display.width", 250)
    kol_tampil = ["solver", "learn_rate", "seed", "iterasi_terpakai", "val_loss", "val_acc",
                  "val_recall", "val_precision", "val_f1", "durasi_detik"]
    print(tuning[kol_tampil].round(4).to_string(index=False))

    # Pemeriksaan keterulangan: konfigurasi Kaya (= pengaturan 03b) dibandingkan dengan val loss 03b.
    # Hanya dicetak; tidak memengaruhi pemilihan.
    sama = tuning[(tuning["solver"] == SOLVER_KAYA) & np.isclose(tuning["learn_rate"], cfg["lr_kaya"])]
    if len(sama) and not MODE_UJI:
        print("\nPemeriksaan keterulangan terhadap 03b (konfigurasi sama, val loss setelah finalisasi BN):")
        for _, r in sama.iterrows():
            v3 = V3_VAL_LOSS[nama].get(int(r["seed"]))
            print(f"  seed {int(r['seed'])}: v5 {r['val_loss']:.4f} | 03b {v3:.4f} | selisih {r['val_loss'] - v3:+.4f}")

    # ----- c. Pemilihan -----
    ring, n_seri = ringkas_tuning(tuning, nama)
    assert (ring["n_seed"] == len(SEEDS_DIPAKAI)).all()
    ring.to_csv(FOLDER_HASIL / f"tuning_ringkas_{nama}.csv", index=False)
    judul(f"{nama} — RINGKASAN TUNING per konfigurasi (rata-rata ± SD {len(SEEDS_DIPAKAI)} seed, VALIDATION)")
    tampil = pd.DataFrame({
        "peringkat": ring["peringkat"], "solver": ring["solver"], "learn_rate": ring["learn_rate"],
        "val_acc": [f"{a:.2f} ± {b:.2f}" for a, b in zip(ring["val_acc_rata2"], ring["val_acc_sd"].fillna(0))],
        "val_f1": [f"{a:.2f} ± {b:.2f}" for a, b in zip(ring["val_f1_rata2"], ring["val_f1_sd"].fillna(0))],
        "val_loss": [f"{a:.4f} ± {b:.4f}" for a, b in zip(ring["val_loss_rata2"], ring["val_loss_sd"].fillna(0))],
        "waktu_rata2": [teks_waktu(d) for d in ring["durasi_rata2_detik"]],
        "Kaya_TableII": np.where(ring["konfigurasi_kaya"], "ya", ""),
        "terpilih": ring["terpilih"]})
    print(tampil.to_string(index=False))
    solver_t, lr_t = ring.loc[0, "solver"], float(ring.loc[0, "learn_rate"])
    if n_seri > 1:
        print(f"\nCatatan: {n_seri} konfigurasi seri pada rata-rata F1 validasi (12 desimal); "
              f"aturan seri dipakai (Kaya Table II -> sgdm -> learning rate lebih besar).")
    seed_t, kandidat = pilih_seed(tuning, solver_t, lr_t)
    print(f"\nKonfigurasi terpilih: {solver_t}, learning rate {lr_t} "
          f"(rata-rata F1 validasi {ring.loc[0, 'val_f1_rata2']:.2f})")
    print("Val loss tiap seed pada konfigurasi terpilih:",
          ", ".join(f"seed {int(s)} = {v:.4f}" for s, v in zip(kandidat["seed"], kandidat["val_loss"])))
    print(f"Model terpilih: seed {seed_t} (val loss terendah)")
    baris_t = tuning[tuning["kode"] == kode_run(nama, solver_t, lr_t, seed_t)].iloc[0]

    # ----- d. Evaluasi model terpilih (TEST dihitung di sini, SEKALI) -----
    judul(f"{nama} — EVALUASI MODEL TERPILIH ({solver_t}, lr {lr_t}, seed {seed_t})")
    kode_t = kode_run(nama, solver_t, lr_t, seed_t)
    model = timm.create_model(cfg["timm"], pretrained=False, num_classes=3).to(DEVICE)
    model.load_state_dict(torch.load(FOLDER_MODEL / f"{kode_t}.pt", map_location=DEVICE))
    BAGIAN = {"Training": train, "Validation": val, "Test": test}
    cms, metrik, prediksi_simpan = {}, {}, []
    for b, t in BAGIAN.items():
        y, pb, lb = prediksi(model, buat_loader(t, transform))
        cms[b], metrik[b] = hitung_metrik(y, pb.argmax(1))
        metrik[b]["loss"] = lb
        prediksi_simpan.append(pd.DataFrame({
            "segmen_id": t["segmen_id"].values, "subset": b,
            "aktual": [KELAS[i] for i in y], "prediksi": [KELAS[i] for i in pb.argmax(1)],
            **{f"prob_{k}": pb[:, i] for i, k in enumerate(KELAS)}}))
    # Pemeriksaan: metrik validasi model yang dimuat ulang harus sama dengan tabel tuning
    assert np.isclose(metrik["Validation"]["f1_score"], baris_t["val_f1"], atol=1e-6)
    assert np.isclose(metrik["Validation"]["loss"], baris_t["val_loss"], atol=1e-4)
    print("Pemeriksaan: metrik validasi model yang dimuat ulang = tabel tuning (OK)")
    for b in BAGIAN:
        m = metrik[b]
        print(f"  {b:<10}: acc {m['accuracy']:.2f} | recall {m['macro_recall']:.2f} | "
              f"precision {m['macro_precision']:.2f} | F1 {m['f1_score']:.2f}")
    print("Confusion matrix test (baris = aktual, kolom = prediksi):")
    print(pd.DataFrame(cms["Test"], index=KELAS, columns=KELAS))
    pd.concat(prediksi_simpan).to_csv(FOLDER_HASIL / f"prediksi_{nama}_v5.csv", index=False)
    pd.concat([pd.DataFrame(cm, index=KELAS, columns=KELAS).rename_axis("aktual").reset_index()
               .assign(subset=b) for b, cm in cms.items()]).to_csv(FOLDER_HASIL / f"cm_{nama}_v5.csv", index=False)

    # ----- e. Fig. 5, fitur GAP, model -----
    gambar_fig5(cms, f"{nama} v5 ({solver_t}, lr {lr_t}, seed {seed_t})", FOLDER_GAMBAR / f"fig5_cm_{nama}_v5.png")
    fitur = ekstrak_gap(model, buat_loader(semua, transform))
    np.save(FOLDER_GAP / f"gap_{nama}_v5.npy", fitur)
    semua[["segmen_id", "kelas", "subset"]].to_csv(FOLDER_GAP / "gap_index.csv", index=False)
    print(f"Fitur GAP: {fitur.shape[0]} citra x {fitur.shape[1]} fitur -> fitur_gap_v5/gap_{nama}_v5.npy")
    del model
    bersihkan_memori()

    shutil.copy2(FOLDER_MODEL / f"{kode_t}.pt", FOLDER_MODEL / f"{nama}_v5.pt")
    if HAPUS_MODEL_TIDAK_TERPILIH:
        terhapus = 0
        for p in FOLDER_MODEL.glob(f"{nama}_*_seed*.pt"):
            p.unlink()
            terhapus += 1
        print(f"Model sementara dihapus: {terhapus} file (model terpilih disimpan sebagai model_v5/{nama}_v5.pt)")

    # ----- Tabel per CNN (digabung oleh 03_2_gabung_tuning_solver_lr) -----
    dur_cfg = ring.loc[0, "durasi_rata2_detik"]
    k = KAYA_TABEL_III_IV[nama]
    v3_2, v3_3, v3_4 = V3_TABEL_II[nama], V3_TABEL_III[nama], V3_TABEL_IV[nama]
    t2 = pd.DataFrame([{
        "network": nama, "solver": solver_t, "learn_rate": lr_t, "seed_terpilih": seed_t,
        "iterasi_terpakai": int(baris_t["iterasi_terpakai"]),
        "training_time_model_terpilih": teks_waktu(baris_t["durasi_detik"]),
        "training_time_rata2_konfigurasi": teks_waktu(dur_cfg),
        "durasi_detik_model_terpilih": round(baris_t["durasi_detik"], 1),
        "Kaya_solver": SOLVER_KAYA, "Kaya_learn_rate": cfg["lr_kaya"], "Kaya_training_time": KAYA_TABEL_II[nama],
        "v3_solver": v3_2[0], "v3_learn_rate": v3_2[1], "v3_training_time_rata2": v3_2[2]}])
    t3 = pd.DataFrame([{
        "network": nama, "train_acc": metrik["Training"]["accuracy"],
        "val_acc": metrik["Validation"]["accuracy"], "test_acc": metrik["Test"]["accuracy"],
        "Kaya_train": k[0], "Kaya_val": k[1], "Kaya_test": k[2],
        "v3_seed": v3_3[0], "v3_train": v3_3[1], "v3_val": v3_3[2], "v3_test": v3_3[3]}]).round(2)
    t4 = pd.DataFrame([{
        "network": nama, "test_acc": metrik["Test"]["accuracy"], "test_recall": metrik["Test"]["macro_recall"],
        "test_precision": metrik["Test"]["macro_precision"], "test_f1": metrik["Test"]["f1_score"],
        "Kaya_acc": k[2], "Kaya_recall": k[3], "Kaya_precision": k[4], "Kaya_f1": k[5],
        "v3_acc": v3_4[0], "v3_recall": v3_4[1], "v3_precision": v3_4[2], "v3_f1": v3_4[3]}]).round(2)
    t2.to_csv(FOLDER_HASIL / f"tabel_II_{nama}.csv", index=False)
    t3.to_csv(FOLDER_HASIL / f"tabel_III_{nama}.csv", index=False)
    t4.to_csv(FOLDER_HASIL / f"tabel_IV_{nama}.csv", index=False)
    with open(FOLDER_HASIL / f"terpilih_{nama}.json", "w") as f:
        json.dump({"network": nama, "solver": solver_t, "learn_rate": lr_t, "seed": seed_t,
                   "jumlah_konfigurasi_seri": n_seri, "mode_uji": MODE_UJI,
                   "torch": torch.__version__, "timm": timm.__version__}, f, indent=2)

    judul(f"{nama} — BARIS TABEL II, III, IV (padanan Kaya)")
    print("Table II :"); print(t2.drop(columns=["durasi_detik_model_terpilih"]).to_string(index=False))
    print("\nTable III:"); print(t3.to_string(index=False))
    print("\nTable IV :"); print(t4.to_string(index=False))

if MODE_UJI:
    print("\nUji coba selesai tanpa error. Hasil uji ada di folder uji_03c/ dan TIDAK dipakai.")
    print("Ubah MODE_UJI = False, lalu Save Version -> Save & Run All untuk tuning penuh.")

# =============================================================================
# MENGEMAS HASIL UNTUK DIUNDUH -> hasil_03c_<CNN>.zip
# =============================================================================
judul("MENGEMAS HASIL")
nama_zip = f"hasil_03c_{'_'.join(CNN_DIJALANKAN)}{'_uji' if MODE_UJI else ''}"
print(f"Tersimpan: /kaggle/working/{nama_zip}.zip")
sys.stdout.flush()
folder_zip = Path("/tmp/hasil_03c")
if folder_zip.exists():
    shutil.rmtree(folder_zip)
for nama_folder in ["hasil_cnn_v5", "fitur_gap_v5", "gambar_v5", "log", "model_v5"]:
    shutil.copytree(FOLDER_KERJA / nama_folder, folder_zip / nama_folder)
shutil.make_archive(str(FOLDER_PROYEK / nama_zip), "zip", folder_zip)
shutil.rmtree(folder_zip)
sys.stdout = sys.stdout.terminal
print(f"Ukuran zip: {(FOLDER_PROYEK / (nama_zip + '.zip')).stat().st_size / 2 ** 20:.0f} MB")
