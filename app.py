import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Load model & scaler ──────────────────────────────────────────────────────
model = pickle.load(open("best_model.pkl", "rb"))
sc    = pickle.load(open("scaler.pkl",     "rb"))

# ── Column order (must match what your model was trained on) ─────────────────
# Edit this list to exactly match X.columns from your notebook
ALL_FEATURE_COLUMNS = [
    'spec_rating', 'Ram', 'Ram_type', 'ROM', 'ROM_type', 'display_size',
    'resolution_width', 'resolution_height', 'warranty', 'GPU_GB',
    'brand_Acer', 'brand_Apple', 'brand_Asus', 'brand_Avita', 'brand_Chuwi',
    'brand_Dell', 'brand_Fujitsu', 'brand_Gigabyte', 'brand_HP', 'brand_Honor',
    'brand_Huawei', 'brand_Infinix', 'brand_LG', 'brand_Lenovo', 'brand_MSI',
    'brand_Microsoft', 'brand_Ninkear', 'brand_Primebook', 'brand_Razer',
    'brand_Realme', 'brand_Samsung', 'brand_Tecno', 'brand_Ultimus',
    'brand_Vaio', 'brand_Walker', 'brand_Wings', 'brand_Xiaomi',
    'brand_Zebronics', 'brand_iBall', 'OS_Chrome OS', 'OS_DOS 3.0 OS',
    'OS_DOS OS', 'OS_Mac 10.15.3\t OS', 'OS_Mac Catalina OS',
    'OS_Mac High Sierra OS', 'OS_Mac OS', 'OS_Ubuntu OS', 'OS_Windows 10  OS',
    'OS_Windows 10 OS', 'OS_Windows 11  OS', 'OS_Windows 11 OS', 'OS_Windows OS',
    'CPU_10 Cores (2P + 8E), 12 Threads', 'CPU_10 Cores (6P + 4E), 16 Threads',
    'CPU_10 Cores (8P + 2E)', 'CPU_10 Cores, 12 Threads', 'CPU_12 Cores',
    'CPU_12 Cores (4P + 8E), 16 Threads', 'CPU_14 Cores (6P + 8E)',
    'CPU_14 Cores (6P + 8E), 20 Threads', 'CPU_14 Cores, 20 Threads',
    'CPU_16 Cores (8P + 8E), 24 Threads', 'CPU_16 Cores, 32 Threads',
    'CPU_20 Threads', 'CPU_24 Cores (8P + 16E)',
    'CPU_24 Cores (8P + 16E), 32 Threads', 'CPU_5 Cores (1P + 4E), 6 Threads',
    'CPU_Dual Core, 2 Threads', 'CPU_Dual Core, 4 Threads',
    'CPU_Hexa Core (2P + 4E), 8 Threads', 'CPU_Hexa Core, 12 Threads',
    'CPU_Octa Core', 'CPU_Octa Core (4P + 4E)',
    'CPU_Octa Core (4P + 4E), 12 Threads', 'CPU_Octa Core, 12 Threads',
    'CPU_Octa Core, 16 Threads', 'CPU_Octa Core, 8 Threads', 'CPU_Quad Core',
    'CPU_Quad Core, 4 Threads', 'CPU_Quad Core, 8 Threads'
]

app = FastAPI(title="Laptop Price Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request schema ────────────────────────────────────────────────────────────
class LaptopFeatures(BaseModel):
    spec_rating:        float = 0
    Ram:                float = 8        # GB
    Ram_type:           int   = 1        # label-encoded
    ROM:                float = 512      # GB
    ROM_type:           int   = 1        # label-encoded
    GPU_GB:             float = 0
    display_size:       float = 15.6
    resolution_width:   int   = 1920
    resolution_height:  int   = 1080
    warranty:           int   = 1        # years
    # One-hot: Brand (only one should be 1)
    brand_Acer:    int = 0; brand_Apple:   int = 0; brand_Asus:    int = 0
    brand_Dell:    int = 0; brand_HP:      int = 0; brand_Lenovo:  int = 0
    brand_MSI:     int = 0; brand_Samsung: int = 0; brand_Toshiba: int = 0
    brand_Xiaomi:  int = 0
    # One-hot: OS
    OS_Chrome_OS:       int = 0
    OS_DOS:             int = 0
    OS_Mac_OS:          int = 0
    OS_Windows_10:      int = 0
    OS_Windows_10_OS:   int = 0
    OS_Windows_11:      int = 0
    OS_Windows_11_OS:   int = 0

# ── Helper: map request → feature dict matching ALL_FEATURE_COLUMNS ──────────
def build_feature_dict(data: LaptopFeatures) -> dict:
    return {
        "spec_rating":          data.spec_rating,
        "Ram":                  data.Ram,
        "Ram_type":             data.Ram_type,
        "ROM":                  data.ROM,
        "ROM_type":             data.ROM_type,
        "GPU_GB":               data.GPU_GB,
        "display_size":         data.display_size,
        "resolution_width":     data.resolution_width,
        "resolution_height":    data.resolution_height,
        "warranty":             data.warranty,
        "brand_Acer":           data.brand_Acer,
        "brand_Apple":          data.brand_Apple,
        "brand_Asus":           data.brand_Asus,
        "brand_Dell":           data.brand_Dell,
        "brand_HP":             data.brand_HP,
        "brand_Lenovo":         data.brand_Lenovo,
        "brand_MSI":            data.brand_MSI,
        "brand_Samsung":        data.brand_Samsung,
        "brand_Toshiba":        data.brand_Toshiba,
        "brand_Xiaomi":         data.brand_Xiaomi,
        "OS_Chrome OS":         data.OS_Chrome_OS,
        "OS_DOS":               data.OS_DOS,
        "OS_Mac OS":            data.OS_Mac_OS,
        "OS_Windows 10":        data.OS_Windows_10,
        "OS_Windows 10 OS":     data.OS_Windows_10_OS,
        "OS_Windows 11":        data.OS_Windows_11,
        "OS_Windows 11 OS":     data.OS_Windows_11_OS,
    }

# ── Predict endpoint ──────────────────────────────────────────────────────────
@app.post("/predict")
def predict(data: LaptopFeatures):
    feat_dict   = build_feature_dict(data)
    series      = pd.Series(feat_dict).reindex(ALL_FEATURE_COLUMNS, fill_value=0)
    df          = pd.DataFrame([series])
    scaled      = sc.transform(df)
    price       = model.predict(scaled)[0]
    return {"predicted_price": round(float(price), 2)}

@app.get("/")
def root():
    return {"message": "Laptop Price Predictor API is running!"}