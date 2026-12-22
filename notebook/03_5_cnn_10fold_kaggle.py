# =============================================================================
# 03_5 — CNN 10-FOLD (skema 7–9): mengukur kestabilan konfigurasi CNN terpilih
# Dijalankan di Kaggle (GPU T4), sama seperti 03_1 dan 03_3.
#
# Tujuan: setiap CNN dilatih ulang 10 kali dengan konfigurasi TERPILIH (hasil 03_3,
# tidak ada tuning ulang), satu kali per fold, memakai pembagian fold yang SAMA
# dengan XGBoost/LightGBM (boosting/hasil/fold_cv.csv). Setiap model fold dinilai pada:
#   (a) fold yang ditahan (bagian data train yang tidak dipakai melatih model fold);
#   (b) data test (untuk rata-rata ± SD Tabel 4.18–4.21).
#
# Konfigurasi terpilih (cnn_final/hasil/terpilih_*.json):
#   ResNet18: sgdm, lr 0,01, B0 C1 D1 A0, seed 43
#   Xception: adam, lr 0,0001, B0 C0 D0 A0, seed 44
#   ResNet50: sgdm, lr 0,01, B0 C0 D1 A0, seed 42
# A0 = checkpoint dengan validation loss terendah -> data validasi (361 segmen) tetap
# dipakai untuk memilih checkpoint, sama seperti model CNN final. Data test tidak
# dipakai selama pelatihan.
#
# Fungsi pelatihan, finalisasi BN, dan metrik disalin APA ADANYA dari 03_3.
# Model CNN final dan fitur GAP TIDAK diubah; hasil skema 1–6 tetap.
#
# Dataset Kaggle yang perlu ditambahkan (Add Input):
#   1. dataset scalogram yang sama dengan 03_3 (berisi scalogram_index.csv dan scalogram/)
#   2. (opsional) file fold_cv.csv dari boosting/hasil/ untuk pemeriksaan; tanpa file ini
#      fold dibuat ulang dengan cara yang sama persis seperti notebook 05 dan 06
# Output: hasil_03e_<CNN>.zip berisi hasil_fold_cnn/ dan log/
# =============================================================================
MODE_UJI = False                      # True: uji singkat (2 fold, sedikit data), hasil TIDAK dipakai
CNN_DIJALANKAN = ["ResNet18"]         # "ResNet18", "Xception", "ResNet50" (boleh lebih dari satu)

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
assert ditemukan, "scalogram_index.csv tidak ditemukan. Tambahkan dataset scalogram yang sama dengan 03_3."
FOLDER_DATA = ditemukan[0].parent
assert (FOLDER_DATA / "scalogram").is_dir(), f"Folder scalogram/ tidak ada di {FOLDER_DATA}"
file_fold = sorted(Path("/kaggle/input").rglob("fold_cv.csv"))
FILE_FOLD = file_fold[0] if file_fold else None     # opsional: hanya untuk pemeriksaan

# --- Lokasi hasil
FOLDER_PROYEK = Path("/kaggle/working")
FOLDER_KERJA = FOLDER_PROYEK / "uji_03e" if MODE_UJI else FOLDER_PROYEK
FOLDER_HASIL = FOLDER_KERJA / "hasil_fold_cnn"
FOLDER_LOG = FOLDER_KERJA / "log"
for f in [FOLDER_HASIL, FOLDER_LOG]:
    f.mkdir(parents=True, exist_ok=True)

KELAS = ["walking", "shuffling", "standing"]
EPOCH = 10
BATCH_SIZE = 16
VALIDASI_SETIAP = 20
MOMENTUM = 0.9
L2 = 1e-4
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
FAKTOR_LR_HEAD = 10
TRANSLASI_MAKS = 30

# --- Konfigurasi terpilih (salinan cnn_final/hasil/terpilih_*.json; A0 untuk ketiganya)
TERPILIH = {
    "ResNet18": {"timm": "resnet18.tv_in1k", "solver": "sgdm", "lr": 0.01, "B": 0, "C": 1, "D": 1, "A": 0, "seed": 43},
    "Xception": {"timm": "legacy_xception.tf_in1k", "solver": "adam", "lr": 0.0001, "B": 0, "C": 0, "D": 0, "A": 0, "seed": 44},
    "ResNet50": {"timm": "resnet50.tv_in1k", "solver": "sgdm", "lr": 0.01, "B": 0, "C": 0, "D": 1, "A": 0, "seed": 42},
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
for nama in CNN_DIJALANKAN:
    assert nama in TERPILIH, f"Nama CNN tidak dikenal: {nama}"
EPOCH_DIPAKAI = 2 if MODE_UJI else EPOCH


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


if hasattr(sys.stdout, "terminal"):
    sys.stdout = sys.stdout.terminal
sys.stdout = CatatOutput(FOLDER_LOG / f"03e_output_{'_'.join(CNN_DIJALANKAN)}{'_uji' if MODE_UJI else ''}.txt")


def judul(teks):
    print("\n" + "=" * 75)
    print(teks)
    print("=" * 75)


judul("PERSIAPAN")
print("Mode uji coba :", MODE_UJI)
print("CNN dijalankan:", CNN_DIJALANKAN)
print("Perangkat     :", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "PERINGATAN: GPU tidak aktif")
print("PyTorch       :", torch.__version__, "| timm:", timm.__version__)
print("Folder data   :", FOLDER_DATA)
index = pd.read_csv(FOLDER_DATA / "scalogram_index.csv")
index["y"] = index["kelas"].map({k: i for i, k in enumerate(KELAS)})

# --- Pembagian fold dibuat ulang PERSIS seperti notebook 05 dan 06:
#     StratifiedKFold(10, shuffle=True, random_state=42) pada data train dengan urutan
#     baris split_har70.csv (urutan scalogram_index.csv sama dengan split_har70.csv).
from sklearn.model_selection import StratifiedKFold
train_semua = index[index["subset"] == "train"].reset_index(drop=True)
assert len(train_semua) == 1682, f"Data train {len(train_semua)} segmen, seharusnya 1682"
nomor_fold = np.zeros(len(train_semua), dtype=int)
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
for k, (_, iv) in enumerate(skf.split(np.zeros(len(train_semua)), train_semua["y"].to_numpy()), start=1):
    nomor_fold[iv] = k
train_semua["fold"] = nomor_fold
if FILE_FOLD is not None:                             # pemeriksaan bila fold_cv.csv ikut diunggah
    lama = pd.read_csv(FILE_FOLD)[["segmen_id", "fold"]]
    cek = train_semua[["segmen_id", "fold"]].merge(lama, on="segmen_id", suffixes=("", "_lama"))
    assert len(cek) == 1682 and (cek["fold"] == cek["fold_lama"]).all(), "Fold berbeda dengan fold_cv.csv"
    print("File fold     : sama persis dengan", FILE_FOLD)
else:
    print("File fold     : dibuat ulang (StratifiedKFold, seed 42), sama dengan cara notebook 05 dan 06")
val = index[index["subset"] == "val"]
test = index[index["subset"] == "test"]
print(pd.crosstab(train_semua["kelas"], train_semua["fold"]).loc[KELAS])
FOLD_DIPAKAI = [1, 2] if MODE_UJI else list(range(1, 11))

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
# MENJALANKAN 10 FOLD PER CNN
# =============================================================================
def baris_metrik(prefix, y, pred):
    cm, m = hitung_metrik(y, pred)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0) * 100
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0) * 100
    hasil = {f"{prefix}_accuracy": m["accuracy"], f"{prefix}_precision": m["macro_precision"],
             f"{prefix}_recall": m["macro_recall"], f"{prefix}_f1": m["f1_score"]}
    if prefix == "test":
        for i, k in enumerate(KELAS):
            hasil.update({f"test_{k}_precision": prec[i], f"test_{k}_recall": rec[i], f"test_{k}_f1": m[f"f1_{k}"]})
    return hasil


for nama in CNN_DIJALANKAN:
    cfg = TERPILIH[nama]
    b, c, d, seed = cfg["B"], cfg["C"], cfg["D"], cfg["seed"]
    judul(f"{nama} — 10 FOLD ({cfg['solver']}, lr {cfg['lr']}, B{b} C{c} D{d} A{cfg['A']}, seed {seed})")
    model_kosong = timm.create_model(cfg["timm"], pretrained=False)
    data_cfg = timm.data.resolve_model_data_config(model_kosong)
    _, H, W = data_cfg["input_size"]
    del model_kosong
    transform = transforms.Compose([transforms.Resize((H, W)), transforms.ToTensor(),
                                    transforms.Normalize(data_cfg["mean"], data_cfg["std"])])
    transform_awal = transforms.Compose([transforms.Resize((H, W)), transforms.ToTensor()])
    normalisasi = transforms.Normalize(data_cfg["mean"], data_cfg["std"])
    loader_val = buat_loader(val if not MODE_UJI else val.head(24), transform)
    test_pakai = test if not MODE_UJI else test.head(24)
    loader_test = buat_loader(test_pakai, transform)

    file_hasil = FOLDER_HASIL / f"fold_{nama}.csv"
    hasil = pd.read_csv(file_hasil) if file_hasil.exists() else pd.DataFrame()
    for k in FOLD_DIPAKAI:
        if len(hasil) and (hasil["fold"] == k).any():
            print(f"\n[fold {k}] sudah ada, dilewati")
            continue
        latih_k = train_semua[train_semua["fold"] != k]
        tahan_k = train_semua[train_semua["fold"] == k]
        if MODE_UJI:
            latih_k, tahan_k = latih_k.groupby("kelas").head(16), tahan_k.head(24)
        print(f"\n[fold {k}] latih {len(latih_k)} segmen | ditahan {len(tahan_k)} segmen")
        terbaik, akhir, riwayat, durasi = latih(cfg, b, c, d, seed, latih_k, transform,
                                                transform_awal, normalisasi, loader_val)
        st = terbaik if cfg["A"] == 0 else akhir
        model = timm.create_model(cfg["timm"], pretrained=False, num_classes=3).to(DEVICE)
        model.load_state_dict(st["state"])
        finalisasi_bn(model, buat_loader(latih_k, transform))      # BN dari data latih fold
        del terbaik, akhir
        baris = {"network": nama, "fold": k, "iterasi_terpakai": st["iterasi"], "durasi_detik": durasi,
                 "n_latih": len(latih_k), "n_ditahan": len(tahan_k)}
        yv, pv, lv = prediksi(model, loader_val)
        baris.update({"val_loss": lv, **baris_metrik("val", yv, pv.argmax(1))})
        yh, ph, _ = prediksi(model, buat_loader(tahan_k, transform))
        baris.update(baris_metrik("cv", yh, ph.argmax(1)))
        yt, pt, _ = prediksi(model, loader_test)
        baris.update(baris_metrik("test", yt, pt.argmax(1)))
        pd.DataFrame({"segmen_id": test_pakai["segmen_id"].values, "fold": k,
                      "aktual": [KELAS[i] for i in yt], "prediksi": [KELAS[i] for i in pt.argmax(1)]}
                     ).to_csv(FOLDER_HASIL / f"prediksi_test_{nama}_fold{k:02d}.csv", index=False)
        riwayat.to_csv(FOLDER_HASIL / f"riwayat_{nama}_fold{k:02d}.csv", index=False)
        del model
        bersihkan_memori()
        print(f"  checkpoint iterasi {baris['iterasi_terpakai']} | fold ditahan F1 {baris['cv_f1']:.2f} | "
              f"test acc {baris['test_accuracy']:.2f}, F1 {baris['test_f1']:.2f} | {durasi / 60:.1f} menit")
        hasil = pd.concat([hasil, pd.DataFrame([baris])], ignore_index=True).sort_values("fold")
        hasil.to_csv(file_hasil, index=False)

    if set(hasil["fold"]) >= set(FOLD_DIPAKAI):
        judul(f"{nama} — RINGKASAN (rata-rata ± SD {len(FOLD_DIPAKAI)} fold)")
        kol = [k for k in hasil.columns if k.startswith(("cv_", "test_"))]
        ring = pd.DataFrame({"metrik": kol, "rata2": hasil[kol].mean().values, "sd": hasil[kol].std(ddof=1).values})
        ring.to_csv(FOLDER_HASIL / f"ringkasan_fold_{nama}.csv", index=False)
        for r in ring.itertuples(index=False):
            print(f"  {r.metrik:28s}: {r.rata2:6.2f} ± {r.sd:.2f}")

# =============================================================================
# MENGEMAS HASIL -> hasil_03e_<CNN>.zip
# =============================================================================
judul("MENGEMAS HASIL")
nama_zip = f"hasil_03e_{'_'.join(CNN_DIJALANKAN)}{'_uji' if MODE_UJI else ''}"
print(f"Tersimpan: /kaggle/working/{nama_zip}.zip")
sys.stdout.flush()
folder_zip = Path("/tmp/hasil_03e")
if folder_zip.exists():
    shutil.rmtree(folder_zip)
for nama_folder in ["hasil_fold_cnn", "log"]:
    shutil.copytree(FOLDER_KERJA / nama_folder, folder_zip / nama_folder)
shutil.make_archive(str(FOLDER_PROYEK / nama_zip), "zip", folder_zip)
shutil.rmtree(folder_zip)
sys.stdout = sys.stdout.terminal
print("Selesai.")
