"""
utils.py — TulparTechAI Ortak Altyapı Katmanı
================================================
Yarışma: Sağlıkta Yapay Zeka — Missense Varyant Patojenite Sınıflandırması
Takım  : TulparTechAI (ID: 923240)

Bu modül; XGBoost, LightGBM, CatBoost ve TabNet baz modellerinin
yanı sıra Lojistik Regresyon Meta-Learner'ın ortak kullandığı tüm
altyapı bileşenlerini barındırır.  Her model bu dosyayı import eder
ve buradaki işlevleri doğrudan kullanır — böylece kod tekrarı sıfıra
indirilir ve deneyler tutarlı biçimde yeniden üretilebilir kalır.

İçerik (bölüm sırasıyla):
  1. Rastgelelik & Deterministik Mod
  2. Loglama
  3. Stratified K-Fold Stratejisi
  4. Metrik Hesaplama (F1, MCC, ROC-AUC, PR-AUC, vb.)
  5. Panel Bazlı Dinamik Eşik Optimizasyonu
  6. OOF Tahmin Kaydetme / Yükleme
  7. Meta-Learner Giriş Matrisini Birleştirme
  8. Maliyet-Duyarlı Ağırlık Hesabı
  9. Optuna Objective Fabrikası (her model için ortak arayüz)
 10. SHAP Açıklanabilirlik Yardımcısı
 11. Model Kaydetme / Yükleme (joblib)
 12. Sonuç Raporlama (konsol + CSV)
"""

# ===========================================================================
# Standart & 3. Taraf Import'lar
# ===========================================================================
import os
import random
import logging
import warnings
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any, Callable

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    average_precision_score,
    matthews_corrcoef,
    precision_recall_curve,
)

import joblib

# Optuna — yalnızca kurulu ise içe aktarılır
try:
    import optuna
    _OPTUNA_AVAILABLE = True
except ImportError:
    _OPTUNA_AVAILABLE = False
    optuna = None  # type: ignore[assignment]

# PyTorch — yalnızca kurulu ise içe aktarılır (TabNet için gerekli)
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

# SHAP — yalnızca kurulu ise içe aktarılır
try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
if _OPTUNA_AVAILABLE:
    optuna.logging.set_verbosity(optuna.logging.WARNING)


# ===========================================================================
# 1. RASTGELELİK & DETERMİNİSTİK MOD
# ===========================================================================

GLOBAL_SEED: int = 42  # Tüm modeller bu seed'i miras alır

# ===========================================================================
# VERİ SETİ SABİTLERİ — Gerçek CSV analizinden türetilmiştir
# ===========================================================================

# ---- Panel kimlik haritası ------------------------------------------------
PANEL_ID_MAP: Dict[int, str] = {
    0: "MASTER",   # 2 353 satır — ana birleşik veri seti
    1: "PAH",      #   388 satır — Fenilalanin Hidroksilaz paneli
    2: "KANSER",   #   372 satır — Herediter Kanser paneli (BRCA1/BRCA2 ağırlıklı)
    3: "CFTR",     #   111 satır — Kistik Fibrozis paneli
}
PANEL_NAME_TO_ID: Dict[str, int] = {v: k for k, v in PANEL_ID_MAP.items()}

# ---- Sütun isimleri -------------------------------------------------------
LABEL_KOLONU: str    = "Label"       # Hedef değişken (0=Benign, 1=Patojenik)
ID_KOLONU: str       = "Variant_ID"  # Benzersiz varyant kimliği — modele girmez
PANEL_KOLONU: str    = "Panel_ID"    # Panel kimliği — gruplamalarda kullanılır

# Modele kesinlikle girmemesi gereken meta sütunlar
META_KOLONLAR: List[str] = [ID_KOLONU, LABEL_KOLONU, PANEL_KOLONU]

# ---- Sütun grupları (prefix bazlı) ----------------------------------------
# AL_  : 277 adet sürekli sayısal özellik — ort. %56.6 eksik (GBDT'de)
# EK_  :   9 adet ek sayısal özellik    — ort. %16.4 eksik
# CAT_ :   5 adet kategorik özellik    — GBDT'de object, TabNet'te int
# AA_  :   2 adet amino asit özelliği  — GBDT'de object, TabNet'te int
KATEGORIK_KOLONLAR_GBDT: List[str] = ["CAT_1","CAT_2","CAT_3","CAT_4","CAT_5","AA_1","AA_2"]

# TabNet embedding boyutu önerisi: min(50, ceil(sqrt(cardinality)) + 1)
# Gerçek veriden ölçülen cardinality değerleri:
KATEGORIK_CARDINALITY: Dict[str, int] = {
    "CAT_1": 31, "CAT_2": 8, "CAT_3": 6,
    "CAT_4": 6,  "CAT_5": 6, "AA_1": 25, "AA_2": 26,
}

# ---- Panel bazlı scale_pos_weight (n_benign / n_patojenik) ----------------
# Gerçek veri sayımından hesaplanmıştır (PSR'deki %80-%20 iddiasından farklı!)
PANEL_SCALE_POS_WEIGHT: Dict[str, float] = {
    "MASTER":  0.461,   # 742  Benign / 1611 Patojenik
    "PAH":     0.448,   # 120  Benign / 268  Patojenik
    "KANSER":  0.200,   # 62   Benign / 310  Patojenik  ← en dengesiz
    "CFTR":    0.233,   # 21   Benign / 90   Patojenik
    "genel":   0.415,   # 945  Benign / 2279 Patojenik
}

# ---- Panel bazlı önerilen CV fold sayıları --------------------------------
# CFTR: 111 satır × 5-Fold → fold başına yalnızca 22 örnek → 3-Fold önerilir
PANEL_FOLD_MAP: Dict[str, int] = {
    "MASTER": 5,
    "PAH":    5,
    "KANSER": 5,
    "CFTR":   3,   # küçük örneklem nedeniyle azaltıldı
    "genel":  5,
}

# ---- Klinik risk konfigürasyonu (panel bazlı eşik optimizasyonu için) -----
# PSR Bölüm 3.5: FN maliyeti yüksek panellerde duyarlılık öncelikli strateji
PANEL_RISK_KONFIGURASYONU: Dict[str, Dict] = {
    "PAH":    {"duyarlilik_onceligi": True,  "duyarlilik_alt_sinir": 0.90},
    "KANSER": {"duyarlilik_onceligi": True,  "duyarlilik_alt_sinir": 0.88},
    "CFTR":   {"duyarlilik_onceligi": True,  "duyarlilik_alt_sinir": 0.87},
    "MASTER": {"duyarlilik_onceligi": False, "duyarlilik_alt_sinir": 0.85},
}


def sabitle_rastgelelik(seed: int = GLOBAL_SEED) -> None:
    """
    Python, NumPy, PyTorch (varsa) ve CUDA ortamlarının rastgeleliğini
    aynı anda kilitler.

    PSR Bölüm 5.4: "Tekrarlanabilirlik için global seed sabitlenmiş ve
    PyTorch CuDNN deterministik moda alınmıştır."

    Parametreler
    ------------
    seed : int
        Kullanılacak global tohum değeri (varsayılan = 42).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if _TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        # CuDNN deterministik mod — PSR 5.4'e uygun
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    logger = logging.getLogger(__name__)
    logger.info("[SEED] Sistem Rastgeleligi Sabitlendi | Global Seed = %d", seed)
    print(f"[SEED] Sistem Rastgeleligi Sabitlendi (Global Seed: {seed})")


# ===========================================================================
# 2. LOGLAMA
# ===========================================================================

def loglama_kur(
    log_dosyasi: Optional[str] = "tulpar_log.txt",
    seviye: int = logging.INFO,
) -> logging.Logger:
    """
    Hem konsola hem dosyaya yazan merkezi bir logger döndürür.

    Parametreler
    ------------
    log_dosyasi : str | None
        Log dosyasının yolu.  None verirseniz yalnızca konsola yazar.
    seviye : int
        logging.INFO, logging.DEBUG vb.

    Döndürür
    --------
    logging.Logger
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_dosyasi:
        Path(log_dosyasi).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_dosyasi, encoding="utf-8"))

    logging.basicConfig(level=seviye, format=fmt, datefmt=datefmt, handlers=handlers)
    return logging.getLogger("TulparTechAI")


# ===========================================================================
# 3. STRATİFİED K-FOLD STRATEJİSİ
# ===========================================================================

def k_fold_stratejisi_getir(
    n_splits: int = 5,
    random_state: int = GLOBAL_SEED,
) -> StratifiedKFold:
    """
    PSR Bölüm 4.1'de belirtilen Stratified 5-Fold Cross-Validation
    nesnesini döndürür.

    Neden Stratified?
    -----------------
    Eğitim/test oranı 80/20 (Patojenik/Benign) olan veri setinde her fold'un
    aynı sınıf dağılımını koruması, özellikle küçük panellerde (CFTR ≈ 60,
    PAH ≈ 200 örnek) tutarlı değerlendirme için zorunludur.

    Parametreler
    ------------
    n_splits     : int   Fold sayısı (varsayılan = 5)
    random_state : int   Shuffle tohumu

    Döndürür
    --------
    sklearn.model_selection.StratifiedKFold
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def panel_bazli_k_fold(
    panel_adi: str,
    random_state: int = GLOBAL_SEED,
) -> StratifiedKFold:
    """
    Panel adına göre doğru fold sayısını otomatik seçer.

    CFTR paneli yalnızca 111 satır içerdiğinden 5-Fold CV uygulandığında
    fold başına yalnızca ~22 örnek düşmekte ve Benign sınıfı (21 adet)
    neredeyse tek bir fold'a sıkışmaktadır.  Bu nedenle CFTR için 3-Fold
    kullanılır; diğer paneller 5-Fold ile değerlendirilir.

    Parametreler
    ------------
    panel_adi    : "MASTER", "PAH", "KANSER", "CFTR" veya "genel"
    random_state : Shuffle tohumu

    Döndürür
    --------
    StratifiedKFold
    """
    n_splits = PANEL_FOLD_MAP.get(panel_adi, 5)
    logger = logging.getLogger(__name__)
    logger.info(
        "[CV] Panel=%s -> %d-Fold StratifiedCV kullanilacak", panel_adi, n_splits
    )
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def X_ve_y_ayir(
    df: pd.DataFrame,
    panel_filtre: Optional[int] = None,
    meta_kolonlar: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Ham DataFrame'den model girdisi (X), etiket (y),
    Variant_ID ve Panel_ID dizilerini güvenli biçimde ayırır.

    Garantiler
    ----------
    - Variant_ID, Label ve Panel_ID asla X'e girmez.
    - `panel_filtre` verilirse yalnızca o panelin satırları döndürülür.
    - Eksik meta sütunlar sessizce göz ardı edilir.

    Parametreler
    ------------
    df           : Ham veri çerçevesi (TULPAR_GBDT veya benzeri)
    panel_filtre : Filtre uygulanacak Panel_ID (int).
                   None verilirse tüm veri kullanılır.
    meta_kolonlar: Hariç tutulacak ek sütunlar.
                   None → [Variant_ID, Label, Panel_ID]

    Döndürür
    --------
    (X, y, variant_ids, panel_ids)
      X            : pd.DataFrame  — özellik matrisi
      y            : np.ndarray    — etiket vektörü (0/1)
      variant_ids  : np.ndarray    — Variant_ID değerleri
      panel_ids    : np.ndarray    — Panel_ID değerleri
    """
    if meta_kolonlar is None:
        meta_kolonlar = META_KOLONLAR

    # Panel filtresi
    if panel_filtre is not None:
        df = df[df[PANEL_KOLONU] == panel_filtre].copy()

    # Etiket ve ID'leri al
    y           = df[LABEL_KOLONU].values.astype(int)
    variant_ids = df[ID_KOLONU].values if ID_KOLONU in df.columns else np.arange(len(df))
    panel_ids   = df[PANEL_KOLONU].values if PANEL_KOLONU in df.columns else np.zeros(len(df), dtype=int)

    # X'i oluştur — meta kolonları çıkar
    cikarilacak = [c for c in meta_kolonlar if c in df.columns]
    X = df.drop(columns=cikarilacak)

    logger = logging.getLogger(__name__)
    logger.info(
        "[DATA] X sekli: %s | Patojenik: %d | Benign: %d | Panel filtre: %s",
        str(X.shape), int((y == 1).sum()), int((y == 0).sum()),
        PANEL_ID_MAP.get(panel_filtre, "genel") if panel_filtre is not None else "genel",
    )
    return X, y, variant_ids, panel_ids




def metrikleri_hesapla(
    y_gercek: np.ndarray,
    y_tahmin: np.ndarray,
    y_olasilik: Optional[np.ndarray] = None,
    esik: float = 0.5,
) -> Dict[str, float]:
    """
    PSR Bölüm 4.2 ve PDR Bölüm 3'te talep edilen tüm metrikleri hesaplar.

    Temel Metrik  : F1-Skoru  (yarışma ana kriteri)
    Ek Metrikler  : MCC, ROC-AUC, PR-AUC, Duyarlılık, Özgüllük,
                    Kesinlik, Dengeli Doğruluk, TP / FP / TN / FN

    Parametreler
    ------------
    y_gercek    : Gerçek etiketler (0 veya 1)
    y_tahmin    : İkili tahminler  (0 veya 1)
    y_olasilik  : Patojenik sınıfı için olasılıklar [0, 1]
                  None ise AUC metrikleri hesaplanmaz.
    esik        : Olasılık → ikili dönüşüm eşiği (varsayılan 0.5).
                  Dinamik eşik kullanılıyorsa bu parametre göz ardı edilir;
                  y_tahmin doğrudan verilmelidir.

    Döndürür
    --------
    dict[str, float]  — Tüm metrik adları ve değerleri
    """
    tn, fp, fn, tp = confusion_matrix(y_gercek, y_tahmin).ravel()
    ozgulluk = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    sonuclar: Dict[str, float] = {
        # --- Yarışma ana kriteri (PSR 7.3) ---
        "F1_Skoru":             f1_score(y_gercek, y_tahmin, zero_division=0),
        # --- PDR Bölüm 3 zorunlu metrikleri ---
        "MCC":                  matthews_corrcoef(y_gercek, y_tahmin),
        # --- Klinik yorumlama metrikleri (PSR 4.2) ---
        "Duyarlilik_Recall":    recall_score(y_gercek, y_tahmin, zero_division=0),
        "Ozgulluk_Specificity": ozgulluk,
        "Kesinlik_Precision":   precision_score(y_gercek, y_tahmin, zero_division=0),
        "Dengeli_Dogruluk":     balanced_accuracy_score(y_gercek, y_tahmin),
        # --- Confusion matrix ham değerleri ---
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
        # --- Genel doğruluk ---
        "Dogruluk_Accuracy":    accuracy_score(y_gercek, y_tahmin),
    }

    if y_olasilik is not None:
        sonuclar["ROC_AUC"] = roc_auc_score(y_gercek, y_olasilik)
        sonuclar["PR_AUC"]  = average_precision_score(y_gercek, y_olasilik)

    return sonuclar


# ===========================================================================
# 5. PANEL BAZLI DİNAMİK EŞİK OPTİMİZASYONU
# ===========================================================================

def optimal_esik_bul(
    y_gercek: np.ndarray,
    y_olasilik: np.ndarray,
    panel_adi: str = "genel",
    duyarlilik_onceligi: bool = False,
    duyarlilik_alt_sinir: float = 0.85,
) -> Tuple[float, float]:
    """
    Precision-Recall eğrisi üzerinden F1'i maksimize eden karar eşiğini
    bulur (PSR Bölüm 4.2, 5.3).

    Klinik Risk Entegrasyonu (PSR Bölüm 3.5):
    - PAH ve CFTR panellerinde yanlış negatif maliyeti yüksek olduğundan
      ``duyarlilik_onceligi=True`` geçildiğinde eşik, belirtilen minimum
      duyarlılık sağlandığı sürece aşağı çekilir.
    - Herediter Kanser panelinde de benzer mantık uygulanır.

    Parametreler
    ------------
    y_gercek             : Gerçek etiketler
    y_olasilik           : Patojenik olasılıkları
    panel_adi            : Loglama için panel adı
    duyarlilik_onceligi  : True → minimum duyarlılık kısıtı aktif
    duyarlilik_alt_sinir : Minimum kabul edilebilir Recall değeri

    Döndürür
    --------
    (optimal_esik, maksimum_f1) : Tuple[float, float]
    """
    prec, rec, thresholds = precision_recall_curve(y_gercek, y_olasilik)

    # F1 = 2 * P * R / (P + R)  —  sıfıra bölme güvenliği
    f1_skorlari = np.where(
        (prec + rec) > 0,
        2 * prec * rec / (prec + rec),
        0.0,
    )

    if duyarlilik_onceligi:
        # Minimum duyarlılık kısıtını sağlayan eşiklerden en iyi F1'i seç
        gecerli_maske = rec[:-1] >= duyarlilik_alt_sinir
        if gecerli_maske.any():
            en_iyi_idx = np.argmax(f1_skorlari[:-1][gecerli_maske])
            optimal_esik = float(thresholds[gecerli_maske][en_iyi_idx])
            en_iyi_f1    = float(f1_skorlari[:-1][gecerli_maske][en_iyi_idx])
        else:
            # Kısıt karşılanamıyorsa saf F1 maksimizasyonuna dön
            en_iyi_idx   = int(np.argmax(f1_skorlari[:-1]))
            optimal_esik = float(thresholds[en_iyi_idx])
            en_iyi_f1    = float(f1_skorlari[:-1][en_iyi_idx])
    else:
        en_iyi_idx   = int(np.argmax(f1_skorlari[:-1]))
        optimal_esik = float(thresholds[en_iyi_idx])
        en_iyi_f1    = float(f1_skorlari[:-1][en_iyi_idx])

    logger = logging.getLogger(__name__)
    logger.info(
        "[THRESHOLD] [%s] Optimal Eşik = %.4f  |  F1 = %.4f  |  "
        "Duyarlılık Önceliği = %s",
        panel_adi, optimal_esik, en_iyi_f1, duyarlilik_onceligi,
    )
    return optimal_esik, en_iyi_f1


def panel_esiklerini_optimize_et(
    y_gercek: np.ndarray,
    y_olasilik: np.ndarray,
    panel_kolonü: Optional[pd.Series] = None,
    panel_konfigurasyonu: Optional[Dict[str, Dict]] = None,
) -> Dict[str, float]:
    """
    Her panel için ayrı ayrı optimal eşik hesaplar.

    PSR Bölüm 4.2: "Her panelin test verisi üzerinde F1 skorunu
    maksimize eden noktalar Optimal Threshold olarak belirlenmiştir."

    Parametreler
    ------------
    y_gercek            : Gerçek etiketler
    y_olasilik          : Olasılıklar (stacking çıkışı)
    panel_kolonü        : Her örnek için panel adı (pd.Series).
                          None verilirse yalnızca "genel" hesaplanır.
    panel_konfigurasyonu: Her panel için {"duyarlilik_onceligi": bool,
                                          "duyarlilik_alt_sinir": float}
                          sözlüğü.  Örn:
                          {
                              "PAH":    {"duyarlilik_onceligi": True,  "duyarlilik_alt_sinir": 0.90},
                              "CFTR":   {"duyarlilik_onceligi": True,  "duyarlilik_alt_sinir": 0.87},
                              "KANSER": {"duyarlilik_onceligi": True,  "duyarlilik_alt_sinir": 0.88},
                              "MASTER": {"duyarlilik_onceligi": False, "duyarlilik_alt_sinir": 0.85},
                          }

    Döndürür
    --------
    dict[str, float]  — Panel adı → optimal eşik
    """
    esikler: Dict[str, float] = {}

    # Genel eşik
    genel_esik, _ = optimal_esik_bul(y_gercek, y_olasilik, panel_adi="genel")
    esikler["genel"] = genel_esik

    if panel_kolonü is not None:
        for panel in panel_kolonü.unique():
            maske = (panel_kolonü == panel).values
            if maske.sum() < 10:
                # Çok az örnek varsa genel eşiği kullan
                esikler[panel] = genel_esik
                continue

            cfg = (panel_konfigurasyonu or {}).get(panel, {})
            esik, _ = optimal_esik_bul(
                y_gercek[maske],
                y_olasilik[maske],
                panel_adi=panel,
                duyarlilik_onceligi=cfg.get("duyarlilik_onceligi", False),
                duyarlilik_alt_sinir=cfg.get("duyarlilik_alt_sinir", 0.85),
            )
            esikler[panel] = esik

    return esikler


# ===========================================================================
# 6. OOF TAHMİN KAYDETME / YÜKLEME
# ===========================================================================

OOF_KLASORU: str = "oof_tahminleri"


def oof_tahminleri_kaydet(
    model_adi: str,
    oof_olasiliklari: np.ndarray,
    y_gercek: np.ndarray,
    klasor: str = OOF_KLASORU,
    variant_ids: Optional[np.ndarray] = None,
) -> str:
    """
    Baz modelin OOF (Out-of-Fold) olasılıklarını Meta-Learner için kaydeder.

    PSR Bölüm 3.6: Meta-Learner, baz model olasılık tahminlerini giriş
    olarak alır; bu nedenle her baz model kendi OOF çıktısını bu işlev
    aracılığıyla paylaşır.

    Parametreler
    ------------
    model_adi        : "xgboost", "lightgbm", "catboost", "tabnet" vb.
    oof_olasiliklari : shape (n_samples,) — patojenik olasılıkları
    y_gercek         : Gerçek etiketler
    klasor           : Kayıt dizini
    variant_ids      : Variant_ID degerleri. None ise 0,1,2,... kullanilir.

    Döndürür
    --------
    str  — Kaydedilen dosyanın tam yolu
    """
    Path(klasor).mkdir(parents=True, exist_ok=True)
    dosya_yolu = os.path.join(klasor, f"{model_adi}_oof.csv")

    if variant_ids is None:
        variant_ids = np.arange(len(y_gercek))

    df = pd.DataFrame({
        "Variant_ID":            variant_ids,
        "y_gercek":              y_gercek,
        f"{model_adi}_olasilik": oof_olasiliklari,
    })
    df.to_csv(dosya_yolu, index=False)

    logger = logging.getLogger(__name__)
    logger.info("[OOF] [%s] OOF kaydedildi -> %s", model_adi, dosya_yolu)
    print(f"[OOF] {model_adi} OOF tahminleri kaydedildi: {dosya_yolu}")
    return dosya_yolu


def oof_tahminlerini_yukle(
    model_adlari: List[str],
    klasor: str = OOF_KLASORU,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Kaydedilmiş OOF dosyalarından Meta-Learner için X_meta, y_meta
    ve variant_ids dizilerini oluşturur.

    Hizalama: Variant_ID sütunu üzerinden inner join yapılır;
    farklı modellerin farklı sırada yazılmış olması sorun çıkarmaz.

    Parametreler
    ------------
    model_adlari : ["xgboost", "lightgbm", "catboost", "tabnet"]
    klasor       : OOF CSV'lerinin bulunduğu dizin

    Döndürür
    --------
    (X_meta, y_meta, variant_ids)
      X_meta      : shape (n_samples, n_base_models)
      y_meta      : shape (n_samples,)
      variant_ids : shape (n_samples,)
    """
    baz: Optional[pd.DataFrame] = None

    for model_adi in model_adlari:
        dosya_yolu = os.path.join(klasor, f"{model_adi}_oof.csv")
        if not os.path.exists(dosya_yolu):
            raise FileNotFoundError(
                f"OOF dosyasi bulunamadi: {dosya_yolu}. "
                f"Once {model_adi} modelini egitin."
            )
        df = pd.read_csv(dosya_yolu)

        # Geriye donuk uyum: eski format 'gercek_deger', yeni format 'y_gercek'
        if "gercek_deger" in df.columns and "y_gercek" not in df.columns:
            df = df.rename(columns={"gercek_deger": "y_gercek"})

        if baz is None:
            baz = df[["Variant_ID", "y_gercek", f"{model_adi}_olasilik"]].copy()
        else:
            baz = baz.merge(
                df[["Variant_ID", f"{model_adi}_olasilik"]],
                on="Variant_ID",
                how="inner",
            )

    assert baz is not None
    variant_ids = baz["Variant_ID"].values
    y_meta      = baz["y_gercek"].values.astype(int)
    oof_kolonlari = [f"{m}_olasilik" for m in model_adlari]
    X_meta = baz[oof_kolonlari].values.astype(np.float64)

    logging.getLogger(__name__).info(
        "[OOF] X_meta sekli: %s | Eksik: %d",
        str(X_meta.shape), int(np.isnan(X_meta).sum()),
    )
    return X_meta, y_meta, variant_ids


# ===========================================================================
# 7. META-LEARNER GİRİŞ MATRİSİNİ BİRLEŞTİRME (test seti için)
# ===========================================================================

def meta_giris_olustur(
    test_olasiliklari: Dict[str, np.ndarray],
) -> np.ndarray:
    """
    Test seti üzerinde her baz modelin tahmin olasılıklarından
    Meta-Learner giriş matrisini oluşturur.

    Parametreler
    ------------
    test_olasiliklari : {"xgboost": array, "lightgbm": array, ...}

    Döndürür
    --------
    np.ndarray — shape (n_test_samples, n_base_models)
    """
    return np.column_stack(list(test_olasiliklari.values()))


# ===========================================================================
# 8. MALİYET-DUYARLI AĞIRLIK HESABI
# ===========================================================================

def sinif_agirligini_hesapla(
    y: np.ndarray,
    yontem: str = "balanced",
    fn_carpani: float = 1.0,
) -> Dict[int, float]:
    """
    PSR Bölüm 3.5 ve 3.6: "Modelin küçük sınıfları (Patojenik) göz ardı
    etmemesi için XGBoost/MLP ve CatBoost'ta maliyete duyarlı öğrenme
    yöntemleri entegre edilmiştir."

    Parametreler
    ------------
    y           : Etiket dizisi
    yontem      : "balanced" — sklearn'ın balanced ağırlık formülü.
                  "manual"   — n_benign / n_patojenik oranı.
    fn_carpani  : Yanlış negatif cezasını artırmak için pozitif sınıf
                  ağırlığını bu katsayıyla çarp (PAH/CFTR için > 1).

    Döndürür
    --------
    dict — {0: w_benign, 1: w_patojenik}
    """
    n_toplam   = len(y)
    n_benign   = int((y == 0).sum())
    n_patojenik = int((y == 1).sum())

    if yontem == "balanced":
        n_sinif = 2
        w_benign    = n_toplam / (n_sinif * n_benign)    if n_benign    > 0 else 1.0
        w_patojenik = n_toplam / (n_sinif * n_patojenik) if n_patojenik > 0 else 1.0
    else:  # "manual"
        w_benign    = 1.0
        w_patojenik = n_benign / n_patojenik if n_patojenik > 0 else 1.0

    w_patojenik *= fn_carpani

    logger = logging.getLogger(__name__)
    logger.info(
        "[WEIGHT] Sinif Agirliklari | Benign=%.3f | Patojenik=%.3f (FN Carpani=%.2f)",
        w_benign, w_patojenik, fn_carpani,
    )
    return {0: w_benign, 1: w_patojenik}


def scale_pos_weight_hesapla(y: np.ndarray) -> float:
    """
    XGBoost'un ``scale_pos_weight`` parametresi için
    n_negatif / n_pozitif oranını döndürür.

    Parametreler
    ------------
    y : Etiket dizisi

    Döndürür
    --------
    float
    """
    n_benign    = int((y == 0).sum())
    n_patojenik = int((y == 1).sum())
    oran = n_benign / n_patojenik if n_patojenik > 0 else 1.0
    logging.getLogger(__name__).info(
        "[SPW] scale_pos_weight = %.3f  (Benign=%d / Patojenik=%d)",
        oran, n_benign, n_patojenik,
    )
    return oran


# ===========================================================================
# 9. OPTUNA OBJECTIVE FABRİKASI
# ===========================================================================

def optuna_objective_olustur(
    model_sinifi: Any,
    X: np.ndarray,
    y: np.ndarray,
    parametre_uzayi_fn: Callable,
    n_splits: int = 5,
    seed: int = GLOBAL_SEED,
    fn_carpani: float = 1.0,
    ek_fit_kwargs: Optional[Dict[str, Any]] = None,
) -> Callable:
    """
    Her baz model için ortak Optuna objective fonksiyonu üretir.

    Tasarım Notları
    ---------------
    • Hedef metrik: Ortalama OOF F1-Skoru (PSR Bölüm 5.3).
    • Her trial kendi Stratified 5-Fold CV'sini çalıştırır.
    • Pruning desteği: ``optuna.exceptions.TrialPruned`` ile erken kesilir.
    • Maliyet-duyarlı ağırlıklar ``fn_carpani`` üzerinden kontrol edilir.

    Parametreler
    ------------
    model_sinifi       : sklearn-uyumlu sınıf (XGBClassifier vb.) VEYA
                         ``fit(X, y, **kwargs)`` arayüzüne sahip herhangi
                         bir nesne üreten fabrika fonksiyonu.
    X                  : Özellik matrisi
    y                  : Etiket dizisi
    parametre_uzayi_fn : trial → dict  —  her model kendi arama uzayını
                         tanımlar ve bu fonksiyonu geçirir.
    n_splits           : CV fold sayısı
    seed               : Rastgelelik tohumu
    fn_carpani         : Pozitif sınıf ağırlık çarpanı (FN maliyet kontrolü)
    ek_fit_kwargs      : fit() çağrısına eklenecek ek argümanlar
                         (örn. eval_set, early_stopping_rounds)

    Döndürür
    --------
    Callable  — Optuna study.optimize() için hazır objective fonksiyonu

    Kullanım Örneği
    ---------------
    >>> from xgboost import XGBClassifier
    >>> def xgb_uzay(trial):
    ...     return {"n_estimators": trial.suggest_int("n_estimators", 100, 500),
    ...             "max_depth":    trial.suggest_int("max_depth", 3, 8),
    ...             "learning_rate":trial.suggest_float("lr", 1e-3, 0.3, log=True)}
    >>> objective = optuna_objective_olustur(XGBClassifier, X_train, y_train, xgb_uzay)
    >>> study = optuna.create_study(direction="maximize")
    >>> study.optimize(objective, n_trials=50)
    """
    skf = k_fold_stratejisi_getir(n_splits=n_splits, random_state=seed)
    agirliklar = sinif_agirligini_hesapla(y, fn_carpani=fn_carpani)
    ornek_agirlik = np.where(y == 1, agirliklar[1], agirliklar[0])

    def objective(trial: "optuna.Trial") -> float:
        parametreler = parametre_uzayi_fn(trial)
        f1_skorlari: List[float] = []

        for fold_no, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            w_tr = ornek_agirlik[train_idx]

            model = model_sinifi(**parametreler)

            fit_kwargs: Dict[str, Any] = {}
            if ek_fit_kwargs:
                fit_kwargs.update(ek_fit_kwargs)

            # sample_weight desteği (sklearn API)
            try:
                model.fit(X_tr, y_tr, sample_weight=w_tr, **fit_kwargs)
            except TypeError:
                # sample_weight kabul etmeyen modeller (örn. bazı TabNet varyantları)
                model.fit(X_tr, y_tr, **fit_kwargs)

            y_pred = model.predict(X_val)
            fold_f1 = f1_score(y_val, y_pred, zero_division=0)
            f1_skorlari.append(fold_f1)

            # Optuna pruning kontrolü
            trial.report(float(np.mean(f1_skorlari)), step=fold_no)
            if trial.should_prune():
                if _OPTUNA_AVAILABLE:
                    raise optuna.exceptions.TrialPruned()
                break

        return float(np.mean(f1_skorlari))

    return objective


def en_iyi_parametreleri_bul(
    study_adi: str,
    objective: Callable,
    n_trials: int = 50,
    timeout: Optional[float] = None,
    direction: str = "maximize",
    seed: int = GLOBAL_SEED,
) -> Dict[str, Any]:
    """
    Optuna study'sini calistirir ve en iyi parametreleri dondurur.

    Parametreler
    ------------
    study_adi  : Study adi (loglarda gorunur)
    objective  : optuna_objective_olustur() ile uretilen fonksiyon
    n_trials   : Deneme sayisi
    timeout    : Saniye cinsinden maksimum sure (None = sinirsiz)
    direction  : "maximize" (F1 icin)
    seed       : Sampler tohumu

    Dondurur
    --------
    dict -- En iyi hiperparametreler
    """
    if not _OPTUNA_AVAILABLE:
        raise ImportError("Optuna kurulu degil. 'pip install optuna' ile kurun.")
    sampler = optuna.samplers.TPESampler(seed=seed)  # type: ignore[union-attr]
    pruner  = optuna.pruners.MedianPruner(n_warmup_steps=3)  # type: ignore[union-attr]
    study   = optuna.create_study(
        study_name=study_adi,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)

    logger = logging.getLogger(__name__)
    logger.info(
        "🏆 [%s] En İyi Trial | F1 = %.4f | Parametreler: %s",
        study_adi, study.best_value, study.best_params,
    )
    print(f"\n🏆 [{study_adi}] En İyi F1 = {study.best_value:.4f}")
    print(f"   Parametreler: {study.best_params}")
    return study.best_params


# ===========================================================================
# 10. SHAP AÇIKLANABİLİRLİK YARDIMCISI
# ===========================================================================

def shap_analizi_yap(
    model: Any,
    X: pd.DataFrame,
    ozellik_gruplari: Optional[Dict[str, List[int]]] = None,
    max_display: int = 20,
    kayit_klasoru: Optional[str] = "shap_ciktilari",
    model_turu: str = "tree",
) -> Optional[np.ndarray]:
    """
    PSR Bölüm 4.4: "SHAP yöntemi kullanılmıştır. Analizler; Popülasyon
    Frekansları, In-silico Risk Skorları, Evrimsel Korunmuşluk,
    Biyokimyasal Etkiler, Yerel Sekans Bağlamı ve Sekans/Değişim Bilgisi
    olmak üzere altı temel işlevsel grup üzerinden yürütülmüştür."

    Parametreler
    ------------
    model            : Eğitilmiş model (XGB, LGB, CatBoost vb.)
    X                : Özellik matrisi (pd.DataFrame — sütun adları önemli)
    ozellik_gruplari : {"Popülasyon Frekansları": [0,1,2], ...} gibi
                       indeks listeleri.  None → bireysel özellik SHAP'i.
    max_display      : Bar plot'ta gösterilecek maksimum özellik sayısı
    kayit_klasoru    : SHAP görsellerinin kaydedileceği dizin.
                       None → kaydetme.
    model_turu       : "tree"   → TreeExplainer  (XGB/LGB/CatBoost)
                       "linear" → LinearExplainer (Meta-LR için)
                       "kernel" → KernelExplainer (genel)

    Döndürür
    --------
    np.ndarray | None — SHAP değerleri (şekil: n_samples × n_features)
    """
    if not _SHAP_AVAILABLE:
        logging.getLogger(__name__).warning(
            "⚠️  SHAP kurulu değil. 'pip install shap' komutuyla kurun."
        )
        return None

    if kayit_klasoru:
        Path(kayit_klasoru).mkdir(parents=True, exist_ok=True)

    # Explainer seç
    if model_turu == "tree":
        explainer = shap.TreeExplainer(model)
        shap_degerleri = explainer.shap_values(X)
        # İkili sınıflandırmada bazı kütüphaneler liste döndürür
        if isinstance(shap_degerleri, list):
            shap_degerleri = shap_degerleri[1]
    elif model_turu == "linear":
        explainer = shap.LinearExplainer(model, X)
        shap_degerleri = explainer.shap_values(X)
    else:
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X, 100))
        shap_degerleri = explainer.shap_values(X)
        if isinstance(shap_degerleri, list):
            shap_degerleri = shap_degerleri[1]

    logger = logging.getLogger(__name__)
    logger.info("🔍 SHAP analizi tamamlandı | Şekil: %s", str(shap_degerleri.shape))

    # Özellik grubu bazlı özetleme (PSR 4.4)
    if ozellik_gruplari:
        grup_ortalama: Dict[str, float] = {}
        for grup_adi, indeksler in ozellik_gruplari.items():
            grup_ortalama[grup_adi] = float(
                np.abs(shap_degerleri[:, indeksler]).mean()
            )
        logger.info("📊 Grup Bazlı Ortalama |SHAP|: %s", grup_ortalama)
        print("\n📊 Grup Bazlı Ortalama |SHAP| Değerleri:")
        for k, v in sorted(grup_ortalama.items(), key=lambda x: -x[1]):
            print(f"   {k:<35} : {v:.5f}")

    return shap_degerleri


# ===========================================================================
# 11. MODEL KAYDETME / YÜKLEME (joblib)
# ===========================================================================

MODEL_KLASORU: str = "egitilmis_modeller"


def modeli_kaydet(
    model: Any,
    model_adi: str,
    klasor: str = MODEL_KLASORU,
    ek_metadata: Optional[Dict] = None,
    metadata: Optional[Dict] = None,   # ek_metadata ile ayni, uyumluluk icin
) -> str:
    """
    Egitilmis modeli joblib ile kaydeder.

    Parametreler
    ------------
    model        : Egitilmis sklearn/XGB/LGB/CatBoost/TabNet nesnesi
    model_adi    : "xgboost", "meta" vb. (.joblib otomatik eklenir)
    klasor       : Kayit dizini
    ek_metadata  : Model ile birlikte saklanacak ek bilgiler (esik vb.)
    metadata     : ek_metadata'nin takma adi (uyumluluk icin)

    Dondurur
    --------
    str -- Kaydedilen dosyanin tam yolu
    """
    # metadata veya ek_metadata'dan birini kullan
    gercek_meta = ek_metadata or metadata
    Path(klasor).mkdir(parents=True, exist_ok=True)
    dosya = os.path.join(klasor, f"{model_adi}.joblib")
    nesne = {"model": model}
    if gercek_meta:
        nesne["metadata"] = gercek_meta
    joblib.dump(nesne, dosya)

    logger = logging.getLogger(__name__)
    logger.info("[SAVE] Model kaydedildi -> %s", dosya)
    print(f"[SAVE] {model_adi} kaydedildi: {dosya}")
    return dosya


def modeli_yukle(
    model_adi: str,
    klasor: str = MODEL_KLASORU,
) -> Tuple[Any, Optional[Dict]]:
    """
    Kaydedilmiş modeli ve metadata'sını yükler.

    Döndürür
    --------
    (model, metadata_dict | None)
    """
    dosya = os.path.join(klasor, f"{model_adi}.joblib")
    if not os.path.exists(dosya):
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {dosya}")
    nesne = joblib.load(dosya)
    model    = nesne["model"]
    metadata = nesne.get("metadata", None)
    logging.getLogger(__name__).info("[LOAD] Model yuklendi <- %s", dosya)
    return model, metadata


# ===========================================================================
# 12. SONUÇ RAPORLAMA
# ===========================================================================

def sonuclari_yazdir(
    metrikler: Dict[str, float],
    model_adi: str = "Model",
    panel_adi: str = "genel",
) -> None:
    """
    Hesaplanan metrikleri bicimli sekilde konsola ve log'a yazar.

    Parametreler
    ------------
    metrikler  : metrikleri_hesapla() ciktisi (veya panel_bazli_tahmin_raporu eki)
    model_adi  : "XGBoost", "Meta-Learner" vb.
    panel_adi  : "MASTER", "KANSER", "PAH", "CFTR", "genel"
    """
    sep = "-" * 55
    print(sep)
    print(f"  {model_adi} | Panel: {panel_adi}")
    print(sep)
    for ad, deger in metrikler.items():
        try:
            # Sayısal değerler → 4 ondalık
            print(f"  {ad:<30} : {float(deger):.4f}")
        except (TypeError, ValueError):
            # String veya None gibi formatlanamayan değerler → düz yaz
            print(f"  {ad:<30} : {deger}")
    print(sep + "\n")
    logging.getLogger(__name__).info(
        "[%s | %s] %s", model_adi, panel_adi, metrikler
    )


def sonuclari_csv_kaydet(
    tum_sonuclar: List[Dict[str, Any]],
    dosya_yolu: str = "sonuclar/tum_model_metrikleri.csv",
) -> None:
    """
    Tüm modellerin / panellerin metrik sözlüklerini tek bir CSV'ye yazar.

    Parametreler
    ------------
    tum_sonuclar : [{"model": "XGBoost", "panel": "genel", "F1_Skoru": ...}, ...]
    dosya_yolu   : Çıktı CSV yolu
    """
    Path(dosya_yolu).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tum_sonuclar).to_csv(dosya_yolu, index=False, encoding="utf-8-sig")
    print(f"\n[CSV] Tum sonuclar kaydedildi -> {dosya_yolu}")
    logging.getLogger(__name__).info("[CSV] Metrik CSV kaydedildi -> %s", dosya_yolu)


# ===========================================================================
# 13. PANEL BAZLI TAHMİN RAPORU — Ana Çıktı Fonksiyonu
# ===========================================================================

def panel_bazli_tahmin_raporu(
    y_olasilik: np.ndarray,
    y_gercek: np.ndarray,
    panel_ids: np.ndarray,
    variant_ids: Optional[np.ndarray] = None,
    esikler: Optional[Dict[str, float]] = None,
    kayit_klasoru: str = "sonuclar",
    model_adi: str = "stacking",
) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Modelin ürettiği TEK olasılık değerini panel bazında yorumlar.

    Mimari Notu
    -----------
    Model, her varyant için yalnızca BİR olasılık üretir:
        P(Patojenik | varyant özellikleri) ∈ [0, 1]

    Bu olasılık:
    1. Her panelin kendi optimal eşiğiyle (dinamik threshold) 0/1 kararına çevrilir.
    2. Panel bazlı metrikler ayrı ayrı hesaplanır ve raporlanır.
    3. Her varyantın panel bilgisi, olasılığı ve kararı tek bir çıktı DataFrame'inde
       birleştirilir — böylece "Kanser varyantlarının doğru bulunma oranı" gibi
       yorumlar Panel_ID filtresiyle rahatça yapılabilir.

    Neden Ayrı Panel Çıktısı YOK?
    ------------------------------
    Panel_ID ile Label arasındaki Mutual Information = 0.0069 (neredeyse sıfır).
    Bu, panel kimliğinin patojenite tahmini için bağımsız bir sinyal taşımadığını
    göstermektedir. PSR Bölüm 3.2: "modelin yalnızca biyolojik ve istatistiksel
    özelliklerden öğrenmesi sağlanmıştır." Dolayısıyla ayrı panel model başlıkları
    (multi-head output) gereksizdir.

    Parametreler
    ------------
    y_olasilik    : shape (n,) — Meta-Learner çıkış olasılıkları
    y_gercek      : shape (n,) — Gerçek etiketler (0/1)
    panel_ids     : shape (n,) — Panel_ID değerleri (0,1,2,3)
    variant_ids   : shape (n,) — Variant_ID değerleri. None → 0,1,2,...
    esikler       : {"MASTER": 0.42, "PAH": 0.38, ...} panel bazlı eşikler.
                    None → önce optimal_esik_bul() ile hesaplanır.
    kayit_klasoru : Çıktı dizini
    model_adi     : Dosya ismi için kullanılır (örn. "stacking_final")

    Döndürür
    --------
    (tahmin_df, panel_metrikleri)

    tahmin_df sütunları:
      Variant_ID | Panel_ID | Panel_Adi | Olasilik | Esik | Tahmin | Gercek |
      Dogru_mu | FP_mi | FN_mi

    panel_metrikleri:
      {"MASTER": {"F1_Skoru": 0.89, ...}, "PAH": {...}, ...}
    """
    Path(kayit_klasoru).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(__name__)

    if variant_ids is None:
        variant_ids = np.arange(len(y_olasilik))

    # ------------------------------------------------------------------ #
    # 1. Panel bazlı eşikleri belirle                                     #
    # ------------------------------------------------------------------ #
    if esikler is None:
        esikler = {}
        panel_seri = pd.Series(
            [PANEL_ID_MAP.get(int(p), "genel") for p in panel_ids]
        )
        for pid, pname in PANEL_ID_MAP.items():
            maske = (panel_ids == pid)
            if maske.sum() < 5:
                esikler[pname] = 0.5
                continue
            cfg = PANEL_RISK_KONFIGURASYONU.get(pname, {})
            esik_val, _ = optimal_esik_bul(
                y_gercek[maske],
                y_olasilik[maske],
                panel_adi=pname,
                duyarlilik_onceligi=cfg.get("duyarlilik_onceligi", False),
                duyarlilik_alt_sinir=cfg.get("duyarlilik_alt_sinir", 0.85),
            )
            esikler[pname] = esik_val
        # Genel eşik
        genel_esik, _ = optimal_esik_bul(y_gercek, y_olasilik, "genel")
        esikler["genel"] = genel_esik

    # ------------------------------------------------------------------ #
    # 2. Her varyant için panel eşiği ile 0/1 kararı üret                #
    # ------------------------------------------------------------------ #
    panel_adlari  = np.array([PANEL_ID_MAP.get(int(p), "genel") for p in panel_ids])
    esik_deger    = np.array([esikler.get(pname, esikler.get("genel", 0.5))
                              for pname in panel_adlari])
    y_tahmin      = (y_olasilik >= esik_deger).astype(int)

    dogru_mu = (y_tahmin == y_gercek).astype(int)
    fp_mi    = ((y_tahmin == 1) & (y_gercek == 0)).astype(int)
    fn_mi    = ((y_tahmin == 0) & (y_gercek == 1)).astype(int)

    tahmin_df = pd.DataFrame({
        "Variant_ID":  variant_ids,
        "Panel_ID":    panel_ids,
        "Panel_Adi":   panel_adlari,
        "Olasilik":    y_olasilik.round(4),
        "Esik":        esik_deger.round(4),
        "Tahmin":      y_tahmin,         # 0=Benign, 1=Patojenik
        "Gercek":      y_gercek,
        "Dogru_mu":    dogru_mu,
        "FP_mi":       fp_mi,            # Yanlis Pozitif
        "FN_mi":       fn_mi,            # Yanlis Negatif (klinik riskli)
    })

    # ------------------------------------------------------------------ #
    # 3. Panel bazlı metrik özeti                                         #
    # ------------------------------------------------------------------ #
    panel_metrikleri: Dict[str, Dict] = {}

    tum_panel_satirlari = []

    for pid, pname in PANEL_ID_MAP.items():
        maske = (panel_ids == pid)
        if maske.sum() == 0:
            continue
        m = metrikleri_hesapla(
            y_gercek[maske],
            y_tahmin[maske],
            y_olasilik[maske],
        )
        m["Panel"] = pname
        m["N_Toplam"] = float(maske.sum())
        m["N_Patojenik"] = float((y_gercek[maske] == 1).sum())
        m["N_Benign"] = float((y_gercek[maske] == 0).sum())
        m["Kullanilan_Esik"] = round(esikler.get(pname, 0.5), 4)
        panel_metrikleri[pname] = m
        tum_panel_satirlari.append(m)
        sonuclari_yazdir(m, model_adi=model_adi, panel_adi=pname)

    # Genel
    m_genel = metrikleri_hesapla(y_gercek, y_tahmin, y_olasilik)
    m_genel["Panel"] = "genel"
    m_genel["N_Toplam"] = float(len(y_gercek))
    m_genel["N_Patojenik"] = float((y_gercek == 1).sum())
    m_genel["N_Benign"] = float((y_gercek == 0).sum())
    m_genel["Kullanilan_Esik"] = round(esikler.get("genel", 0.5), 4)
    panel_metrikleri["genel"] = m_genel
    tum_panel_satirlari.append(m_genel)
    sonuclari_yazdir(m_genel, model_adi=model_adi, panel_adi="genel")

    # ------------------------------------------------------------------ #
    # 4. Dosyaya yaz                                                      #
    # ------------------------------------------------------------------ #
    # Varyant bazlı tahmin tablosu
    tahmin_csv = os.path.join(kayit_klasoru, f"{model_adi}_tahminler.csv")
    tahmin_df.to_csv(tahmin_csv, index=False, encoding="utf-8-sig")

    # Panel bazlı metrik özeti
    metrik_csv = os.path.join(kayit_klasoru, f"{model_adi}_panel_metrikleri.csv")
    pd.DataFrame(tum_panel_satirlari).to_csv(metrik_csv, index=False, encoding="utf-8-sig")

    logger.info("[RAPOR] Tahmin tablosu -> %s", tahmin_csv)
    logger.info("[RAPOR] Panel metrikleri -> %s", metrik_csv)
    print(f"\n[RAPOR] Tahmin tablosu    -> {tahmin_csv}")
    print(f"[RAPOR] Panel metrikleri  -> {metrik_csv}")

    return tahmin_df, panel_metrikleri


def hata_analizi_raporu(
    tahmin_df: pd.DataFrame,
    kayit_klasoru: str = "sonuclar",
    model_adi: str = "stacking",
) -> pd.DataFrame:
    """
    PSR Bölüm 4.3'te tanımlanan 4 hata senaryosunu destekleyen
    Yanlış Pozitif (FP) ve Yanlış Negatif (FN) kayıtlarını çıkarır.

    Klinik öncelik:
    - FN (Yanlis Negatif): Patojenik varyant "Benign" tahmin edildi
      → Tanı gecikmesi — PSR'e göre asimetrik maliyet taşır, öncelikli izle
    - FP (Yanlis Pozitif): Benign varyant "Patojenik" tahmin edildi
      → Gereksiz kaygı/işlem

    Parametreler
    ------------
    tahmin_df     : panel_bazli_tahmin_raporu() çıktısı
    kayit_klasoru : Kayıt dizini
    model_adi     : Dosya ismi öneki

    Döndürür
    --------
    pd.DataFrame  — FP ve FN satırları (panel bazlı istatistiklerle birlikte)
    """
    Path(kayit_klasoru).mkdir(parents=True, exist_ok=True)

    hatalar = tahmin_df[(tahmin_df["FP_mi"] == 1) | (tahmin_df["FN_mi"] == 1)].copy()
    hatalar["Hata_Turu"] = hatalar["FP_mi"].map({1: "FP"}).fillna(
        hatalar["FN_mi"].map({1: "FN"})
    )

    # Panel bazlı hata istatistikleri
    print("\n=== Panel Bazli Hata Analizi ===")
    for pname in list(PANEL_ID_MAP.values()) + ["genel"]:
        if pname == "genel":
            sub = hatalar
            toplam = len(tahmin_df)
        else:
            sub = hatalar[hatalar["Panel_Adi"] == pname]
            toplam = len(tahmin_df[tahmin_df["Panel_Adi"] == pname])

        fp = (sub["FP_mi"] == 1).sum()
        fn = (sub["FN_mi"] == 1).sum()
        hata_orani = (fp + fn) / toplam if toplam > 0 else 0

        print(
            f"  {pname:<8}: FP={fp:3d} | FN={fn:3d} | "
            f"Hata Orani=%{hata_orani*100:.1f}"
        )

    dosya = os.path.join(kayit_klasoru, f"{model_adi}_hatalar.csv")
    hatalar.to_csv(dosya, index=False, encoding="utf-8-sig")
    print(f"[HATA] Hata kayitlari -> {dosya}")
    logging.getLogger(__name__).info("[HATA] -> %s", dosya)
    return hatalar




if __name__ == "__main__":
    logger = loglama_kur()
    sabitle_rastgelelik()

    # --- Sentetik veri ile birim test ---
    from sklearn.datasets import make_classification

    X_demo, y_demo = make_classification(
        n_samples=500, n_features=20, weights=[0.8, 0.2],
        random_state=GLOBAL_SEED,
    )

    skf = k_fold_stratejisi_getir()
    logger.info("K-Fold nesnesi: %s", skf)

    agirliklar = sinif_agirligini_hesapla(y_demo)
    logger.info("Sınıf ağırlıkları: %s", agirliklar)

    spw = scale_pos_weight_hesapla(y_demo)
    logger.info("scale_pos_weight: %.3f", spw)

    # Sahte olasılık ile metrik testi
    np.random.seed(GLOBAL_SEED)
    y_prob_demo = np.random.rand(len(y_demo))
    y_pred_demo = (y_prob_demo >= 0.5).astype(int)

    metrikler_demo = metrikleri_hesapla(y_demo, y_pred_demo, y_prob_demo)
    sonuclari_yazdir(metrikler_demo, model_adi="Demo", panel_adi="genel")

    esik, f1_max = optimal_esik_bul(y_demo, y_prob_demo, panel_adi="genel")
    print(f"\n[OK] utils.py birim testi basariyla tamamlandi.")
    print(f"     Optimal Esik = {esik:.4f}  |  Maks F1 = {f1_max:.4f}")
