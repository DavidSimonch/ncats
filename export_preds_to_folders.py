from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


BASE = Path("/Users/simonchi/Documents/cats_IA/ncats")
TEST_CSV = BASE / "dataset/test/test_images.csv"
PRED_DIR = BASE / "dataset/predict"
NPZ_ARTEFACT = PRED_DIR / "preds_v1.npz"
CSV_ARTEFACT = PRED_DIR / "preds_v1.csv"

CAT_DIR = PRED_DIR / "cat"
NOCAT_DIR = PRED_DIR / "nocat"
CAT_DIR.mkdir(parents=True, exist_ok=True)
NOCAT_DIR.mkdir(parents=True, exist_ok=True)

# 1) Cargar test y normalizar igual que en ncats.py
test_data_flat = np.loadtxt(TEST_CSV, delimiter=',')
test_data = test_data_flat / 255.0
n, d = test_data.shape
H = W = int(round((d / 3) ** 0.5)); C = 3

# Reconstrucción a imagen; usa uint8 para “foto” estándar
imgs_uint8 = (test_data.reshape(n, H, W, C) * 255.0).astype(np.uint8)

# 2) Cargar predicciones desde artefacto
if NPZ_ARTEFACT.exists():
    art = np.load(NPZ_ARTEFACT)
    probs = art["probs"]
    labels = art["labels"].astype(int)
    threshold = float(art.get("threshold", np.array([0.5]))[0])
elif CSV_ARTEFACT.exists():
    data = np.loadtxt(CSV_ARTEFACT, delimiter=",", skiprows=1)
    probs = data[:,1]
    labels = data[:,2].astype(int)
    threshold = 0.5
else:
    raise FileNotFoundError("No encontré preds_v1.npz ni preds_v1.csv en /predict")

# 3) Guardar por clase
pad = len(str(n))
for i in range(n):
    out_dir = CAT_DIR if labels[i] == 1 else NOCAT_DIR
    fname = f"img_{str(i+1).zfill(pad)}_p{probs[i]:.2f}.png"
    plt.imsave(out_dir / fname, imgs_uint8[i])

print(f"Export completo: {n} imágenes → {CAT_DIR} / {NOCAT_DIR} (thr={threshold})")