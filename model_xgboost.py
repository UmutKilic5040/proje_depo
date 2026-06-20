"""
model_xgboost.py — TulparTechAI XGBoost Baz Modeli
=====================================================
Yarisma  : Saglikta Yapay Zeka — Missense Varyant Patojenite Siniflandirmasi
Takim    : TulparTechAI (ID: 923240)

Bu modul; Heterojen Yigilama (Stacking) toplulugunun XGBoost baz modelini
icerir. Optuna ile hiperparametre optimizasyonu yapilir, 5-Fold Stratified
Cross-Validation ile OOF tahminleri uretilir, sonra tam veri seti ile
final model yeniden egitilir. SHAP TreeExplainer ile aciklanabilirlik
grafikleri olusturulur.

Bolumler:
  1. Import'lar
  2. Sabitler
  3. Optuna Parametre Uzayi ve Objective Fonksiyonu
  4. OOF Egitim Fonksiyonu
  5. SHAP Gorsel Kayit Fonksiyonu
  6. Ana Fonksiyon (main)
  7. Giris Noktasi

Kullanim:
    python model_xgboost.py
"""

# ===========================================================================
# 1. IMPORT'LAR
# ===========================================================================

import os
import sys
import warnings
import logging

import numpy as np
import pandas as pd
from pathlib import Path

try:
    import xgboost as xgb
    from xgboost import XGBClassifier
except ImportError:
    raise ImportError(
        "XGBoost kurulu degil. Lutfen kurun: pip install xgboost"
    )

# enable_categorical parametresi XGBoost >= 1.6.0 surumunde desteklenir.
# Bu kod, CAT_/AA_ kategorik sutunlarini 'category' dtype olarak XGBoost'a
# verdigi icin daha eski surumlerde calismaz.
_xgb_surum_parcalari = tuple(int(p) for p in xgb.__version__.split(".")[:2])
if _xgb_surum_parcalari < (1, 6):
    raise RuntimeError(
        f"[VERSION] Kurulu XGBoost surumu ({xgb.__version__}) cok eski.\n"
        f"          Bu script 'enable_categorical' ozelligini kullanir, "
        f"bu ozellik XGBoost >= 1.6.0 gerektirir.\n"
        f"          Lutfen surumu yukseltin: pip install -U xgboost"
    )

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA_VAR = True
except ImportError:
    optuna = None
    _OPTUNA_VAR = False

try:
    import shap
    _SHAP_VAR = True
except ImportError:
    shap = None
    _SHAP_VAR = False

import matplotlib
matplotlib.use("Agg")  # Goruntusuz (headless) mod — sunucu ortamlari icin
import matplotlib.pyplot as plt

# utils.py'nin bulundugu dizini sys.path'e ekle
sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    sabitle_rastgelelik,
    loglama_kur,
    k_fold_stratejisi_getir,
    X_ve_y_ayir,
    metrikleri_hesapla,
    sonuclari_yazdir,
    oof_tahminleri_kaydet,
    modeli_kaydet,
    scale_pos_weight_hesapla,
    en_iyi_parametreleri_bul,
    GLOBAL_SEED,
    OOF_KLASORU,
    MODEL_KLASORU,
    PANEL_ID_MAP,
    PANEL_SCALE_POS_WEIGHT,
    KATEGORIK_KOLONLAR_GBDT,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger("TulparTechAI.XGBoost")

# ===========================================================================
# 2. SABITLER
# ===========================================================================

MODEL_ADI    = "xgboost"
VERI_DOSYASI = "TULPAR_GBDT_HAZIR_VERI.csv"
SHAP_KLASORU = "shap_ciktilari"
N_TRIALS     = 50       # Optuna deneme sayisi
EARLY_STOP   = 50       # Early stopping rounds (CV sirasinda)
N_JOBS       = -1       # Paralel is parcacigi (-1 = tum cekirdekler)

# Optuna mevcut degilse kullanilacak varsayilan parametreler
VARSAYILAN_PARAMS = {
    "n_estimators":     500,
    "max_depth":        5,
    "learning_rate":    0.05,
    "min_child_weight": 3,
    "subsample":        0.8,
    "colsample_bytree": 0.75,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "gamma":            0.0,
    "tree_method":      "hist",
    "eval_metric":      "logloss",
    "verbosity":        0,
    "random_state":     GLOBAL_SEED,
    "n_jobs":           N_JOBS,
    "enable_categorical": True,
}


# ===========================================================================
# 3. OPTUNA PARAMETRE UZAYI VE OBJECTIVE FONKSIYONU
# ===========================================================================

def xgb_parametre_uzayi(trial: "optuna.Trial") -> dict:
    """
    Optuna trial nesnesi icin XGBoost hiperparametre uzayini tanimlar.

    Parametreler
    ------------
    trial : optuna.Trial
        Gecerli Optuna deneme nesnesi.

    Dondurur
    --------
    dict
        XGBClassifier'a dogrudan aktarilabilecek parametre sozlugu.
    """
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.05),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0, step=0.05),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


def xgb_objective_olustur(
    X: pd.DataFrame,
    y: np.ndarray,
    spw: float,
    n_splits: int = 5,
) -> "optuna.Trial":
    """
    XGBoost icin Optuna objective kapamasini (closure) olusturur ve dondurur.

    Her trial; StratifiedKFold ile 5-Fold CV calistirir, XGBClassifier egitir,
    dogrulama setinde F1 skoru hesaplar. Erken kesilme (pruning) desteklenir.

    Parametreler
    ------------
    X        : pd.DataFrame
        Ozellik matrisi (Panel_ID, Label, Variant_ID icermez).
    y        : np.ndarray
        Ikili etiket vektoru (0=Benign, 1=Patojenik).
    spw      : float
        XGBoost scale_pos_weight parametresi (n_negatif / n_pozitif).
    n_splits : int
        Stratified K-Fold bolme sayisi (varsayilan=5).

    Dondurur
    --------
    Callable
        Optuna study.optimize() icin hazir objective fonksiyonu.
    """
    from sklearn.metrics import f1_score as _f1_score

    skf = k_fold_stratejisi_getir(n_splits=n_splits)

    def objective(trial: "optuna.Trial") -> float:
        """
        Tek bir Optuna trial'i icin ortalama OOF F1 skorunu dondurur.

        Parametreler
        ------------
        trial : optuna.Trial

        Dondurur
        --------
        float
            n_splits fold uzerinden ortalama F1 skoru.
        """
        params = xgb_parametre_uzayi(trial)

        # XGBoost'a ozgu sabit parametreler
        params.update({
            "tree_method":   "hist",
            "eval_metric":   "logloss",
            "verbosity":     0,
            "random_state":  GLOBAL_SEED,
            "n_jobs":        N_JOBS,
            "scale_pos_weight": spw,
            "early_stopping_rounds": EARLY_STOP,
            "enable_categorical": True,
        })

        fold_f1_listesi = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train = X.iloc[train_idx]
            X_val   = X.iloc[val_idx]
            y_train = y[train_idx]
            y_val   = y[val_idx]

            model = XGBClassifier(**params)

            # Early stopping: dogrulama seti ile izleme
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                
                verbose=False,
            )

            y_pred  = model.predict(X_val)
            fold_f1 = float(_f1_score(y_val, y_pred, zero_division=0))
            fold_f1_listesi.append(fold_f1)

            # Optuna pruning raporu — her fold sonrasi gonder
            trial.report(fold_f1, fold_idx)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return float(np.mean(fold_f1_listesi))

    return objective


# ===========================================================================
# 4. OOF EGITIM FONKSIYONU
# ===========================================================================

def xgb_oof_egit(
    X: pd.DataFrame,
    y: np.ndarray,
    variant_ids: np.ndarray,
    best_params: dict,
    spw: float,
    n_splits: int = 5,
) -> tuple:
    """
    En iyi hiperparametrelerle 5-Fold Stratified CV uygular ve OOF
    (Out-of-Fold) olasiliklarini uretir.

    Her fold icin bireysel metrikler hesaplanir ve yazdirilir.
    Genel OOF metrikleri tum veri seti uzerinden raporlanir.

    Parametreler
    ------------
    X           : pd.DataFrame
        Ozellik matrisi.
    y           : np.ndarray
        Ikili etiket vektoru.
    variant_ids : np.ndarray
        Her ornege karsilik gelen Variant_ID degerleri.
    best_params : dict
        Optuna'dan veya varsayilan sozlukten gelen en iyi parametreler.
    spw         : float
        scale_pos_weight degeri.
    n_splits    : int
        Fold sayisi (varsayilan=5).

    Dondurur
    --------
    tuple
        (oof_probs, fold_metrics_list, overall_metrics)
        - oof_probs        : np.ndarray, sekil (n_samples,)
        - fold_metrics_list: list of dict, her fold metrikleri
        - overall_metrics  : dict, tum OOF uzerinden metrikler
    """
    from sklearn.metrics import f1_score as _f1_score

    skf = k_fold_stratejisi_getir(n_splits=n_splits)

    # Tam parametre sozlugu olustur — XGBoost sabitlerini ekle
    params = dict(best_params)
    params.update({
        "tree_method":      "hist",
        "eval_metric":      "logloss",
        "verbosity":        0,
        "random_state":     GLOBAL_SEED,
        "n_jobs":           N_JOBS,
        "scale_pos_weight": spw,
        "early_stopping_rounds": EARLY_STOP,
        "enable_categorical": True,
    })

    oof_probs       = np.zeros(len(y), dtype=np.float64)
    fold_metrics_list = []

    logger.info("[TRAIN] XGBoost OOF egitimi basliyor | %d-Fold | N=%d", n_splits, len(y))
    print(f"\n[TRAIN] XGBoost {n_splits}-Fold OOF Egitimi Basliyor (N={len(y)})")
    print("-" * 60)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx],       y[val_idx]

        model = XGBClassifier(**params)

        # Early stopping ile egit
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            
            verbose=False,
        )

        # OOF olasiliklari topla
        val_probs = model.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = val_probs

        # Fold metrikleri
        y_pred_val = (val_probs >= 0.5).astype(int)
        fold_met   = metrikleri_hesapla(y_val, y_pred_val, val_probs)
        fold_metrics_list.append(fold_met)

        fold_f1 = fold_met["F1_Skoru"]
        logger.info(
            "[FOLD %d/%d] F1=%.4f | AUC=%.4f | MCC=%.4f | n_best=%d",
            fold_idx, n_splits,
            fold_f1,
            fold_met.get("ROC_AUC", 0.0),
            fold_met.get("MCC", 0.0),
            model.best_iteration if hasattr(model, "best_iteration") else -1,
        )
        print(
            f"[FOLD {fold_idx}/{n_splits}] "
            f"F1={fold_f1:.4f}  "
            f"AUC={fold_met.get('ROC_AUC', 0.0):.4f}  "
            f"MCC={fold_met.get('MCC', 0.0):.4f}  "
            f"Recall={fold_met.get('Duyarlilik_Recall', 0.0):.4f}"
        )

    # Genel OOF metrikleri — esik 0.5
    oof_preds    = (oof_probs >= 0.5).astype(int)
    overall_met  = metrikleri_hesapla(y, oof_preds, oof_probs)

    print("\n" + "=" * 60)
    print("[OOF] Genel OOF Sonuclari:")
    sonuclari_yazdir(overall_met, model_adi="XGBoost", panel_adi="genel")

    # Fold F1 istatistikleri
    fold_f1_deger = [m["F1_Skoru"] for m in fold_metrics_list]
    print(
        f"\n[SUMMARY] Fold F1 Ort={np.mean(fold_f1_deger):.4f} "
        f"+/- {np.std(fold_f1_deger):.4f} "
        f"| Min={np.min(fold_f1_deger):.4f} "
        f"| Max={np.max(fold_f1_deger):.4f}"
    )
    logger.info(
        "[OOF] Genel F1=%.4f | ROC_AUC=%.4f | MCC=%.4f",
        overall_met["F1_Skoru"],
        overall_met.get("ROC_AUC", 0.0),
        overall_met.get("MCC", 0.0),
    )

    return oof_probs, fold_metrics_list, overall_met


# ===========================================================================
# 5. SHAP GORSEL KAYIT FONKSIYONU
# ===========================================================================

def xgb_shap_kaydet(
    model: "XGBClassifier",
    X: pd.DataFrame,
    dosya_adi: str = None,
) -> None:
    """
    XGBoost modeli icin SHAP TreeExplainer kullanarak aciklanabilirlik
    gorselleri olusturur ve kaydeder.

    Olusan gorsel iki alt grafik icerir:
      - Ust: Bar plot (global ozellik onemi, en onemli 20 ozellik)
      - Alt: Beeswarm plot (ozellik etkisi + yonu, en onemli 20 ozellik)

    X 500 satirdan fazla ise rastgele 500 ornek orneklenir (hiz icin).

    Parametreler
    ------------
    model     : XGBClassifier
        Egitilmis XGBoost modeli (TreeExplainer destekler).
    X         : pd.DataFrame
        Ozellik matrisi (orijinal sutun adlariyla).
    dosya_adi : str, optional
        Cikti PNG dosya adi. None verilirse 'xgboost_shap.png' kullanilir.

    Dondurur
    --------
    None
    """
    if not _SHAP_VAR:
        print("[SHAP] SHAP kutuphanesi bulunamadi. Atlanıyor. (pip install shap)")
        logger.warning("[SHAP] SHAP yuklu degil — gorsel uretilemiyor.")
        return

    # Cikti dizini olustur
    Path(SHAP_KLASORU).mkdir(parents=True, exist_ok=True)

    if dosya_adi is None:
        dosya_adi = f"{MODEL_ADI}_shap.png"

    kayit_yolu = os.path.join(SHAP_KLASORU, dosya_adi)

    # Ornekleme — buyuk veri setlerinde hizlandirir
    if len(X) > 500:
        rng      = np.random.default_rng(GLOBAL_SEED)
        idx      = rng.choice(len(X), size=500, replace=False)
        X_orneklem = X.iloc[idx].reset_index(drop=True)
        logger.info("[SHAP] Buyuk veri: %d satirdan 500 ornek alindi.", len(X))
        print(f"[SHAP] Buyuk veri seti — 500 ornek uzerinde SHAP hesaplaniyor ({len(X)} satirdan).")
    else:
        X_orneklem = X.reset_index(drop=True)

    print(f"[SHAP] TreeExplainer olusturuluyor (N={len(X_orneklem)})...")
    logger.info("[SHAP] TreeExplainer baslatiliyor | Orneklem N=%d", len(X_orneklem))

    try:
        explainer   = shap.TreeExplainer(model)
        explanation = explainer(X_orneklem)

        # XGBoost binary classification: explanation.values sekli (N, F, 1) olabilir
        # shap.Explanation nesnesi kullanirsak plots dogrudan onu kabul eder
        # Ama eski SHAP versiyonlarinda np.ndarray donebilir; her iki durumu ele al
        if hasattr(explanation, "values") and explanation.values.ndim == 3:
            # (N, F, 1) -> (N, F) — pozitif sinif icin
            shap_vals = explanation.values[:, :, 1] if explanation.values.shape[2] == 2 else explanation.values[:, :, 0]
            explanation_plot = shap.Explanation(
                values=shap_vals,
                base_values=explanation.base_values[:, 1] if explanation.base_values.ndim == 2 else explanation.base_values,
                data=X_orneklem.values,
                feature_names=list(X_orneklem.columns),
            )
        else:
            explanation_plot = explanation

        # --- Gorsel: 2 alt grafik ---
        fig, axes = plt.subplots(2, 1, figsize=(14, 20))
        fig.suptitle(
            "XGBoost — SHAP Aciklanabilirlik Grafikleri\n"
            f"TulparTechAI | N_orneklem={len(X_orneklem)}",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )

        # Ust: Bar plot (global onem)
        plt.sca(axes[0])
        shap.plots.bar(explanation_plot, max_display=20, show=False)
        axes[0].set_title("Global Ozellik Onemi (|SHAP| Ortalamasi)", fontsize=12, pad=10)

        # Alt: Beeswarm plot (yon + buyukluk)
        plt.sca(axes[1])
        shap.plots.beeswarm(explanation_plot, max_display=20, show=False)
        axes[1].set_title("SHAP Beeswarm (Ozellik Etkisi ve Yonu)", fontsize=12, pad=10)

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"[SHAP] Gorsel kaydedildi: {kayit_yolu}")
        logger.info("[SHAP] Gorsel kaydedildi -> %s", kayit_yolu)

    except Exception as exc:
        logger.error("[SHAP] SHAP analizi sirasinda hata: %s", str(exc), exc_info=True)
        print(f"[SHAP] HATA — SHAP grafigi olusturulamadi: {exc}")
        plt.close("all")


# ===========================================================================
# 6. ANA FONKSIYON
# ===========================================================================

def main() -> None:
    """
    XGBoost baz modelinin tam egitim akisini yonetir.

    Adimlar:
        1. Loglama ve rastgelelik kurulumu
        2. Veri dosyasini yukle (TULPAR_GBDT_HAZIR_VERI.csv)
        3. X, y, variant_ids ayir (Panel_ID filtresi YOK — unified egitim)
        4. scale_pos_weight hesapla
        5. Optuna ile hiperparametre optimizasyonu (N_TRIALS=50)
           veya varsayilan parametreler (Optuna yoksa)
        6. 5-Fold OOF egitim ve metrik raporu
        7. OOF tahminlerini kaydet
        8. Tam veri seti ile final modeli yeniden egit
        9. Final modeli kaydet (metadata ile)
       10. SHAP analizi ve gorsel kayit
       11. Ozet raporu yazdir

    Dondurur
    --------
    None
    """
    # --- 1. Loglama ve rastgelelik ---
    log_dosyasi = os.path.join(str(Path(__file__).parent), "tulpar_log.txt")
    loglama_kur(log_dosyasi=log_dosyasi)
    sabitle_rastgelelik(GLOBAL_SEED)

    print("\n" + "=" * 65)
    print("  TulparTechAI | XGBoost Baz Model Egitimi")
    print("=" * 65)
    logger.info("[START] model_xgboost.py baslatildi.")

    # --- 2. Veri yukle ---
    script_dizin = Path(__file__).parent
    veri_yolu    = script_dizin / VERI_DOSYASI

    if not veri_yolu.exists():
        raise FileNotFoundError(
            f"[ERROR] Veri dosyasi bulunamadi: {veri_yolu}\n"
            f"        Lutfen '{VERI_DOSYASI}' dosyasini {script_dizin} dizinine koyun."
        )

    print(f"\n[INFO] Veri yukleniyor: {veri_yolu}")
    logger.info("[DATA] Veri dosyasi: %s", str(veri_yolu))
    df = pd.read_csv(veri_yolu)
    print(f"[INFO] Ham veri sekli: {df.shape[0]} satir x {df.shape[1]} sutun")
    logger.info("[DATA] Ham veri sekli: %s", str(df.shape))

    # --- 3. X, y, variant_ids ayir (Panel_ID filtresi yok — unified) ---
    X, y, variant_ids, panel_ids = X_ve_y_ayir(df, panel_filtre=None)

    # XGBoost enable_categorical icin kategorik sutunlari 'category' tipine cevir
    for kolon in KATEGORIK_KOLONLAR_GBDT:
        if kolon in X.columns:
            X[kolon] = X[kolon].astype("category")

    n_patojenik = int((y == 1).sum())
    n_benign    = int((y == 0).sum())
    print(f"[INFO] Ozellik matrisi sekli : {X.shape}")
    print(f"[INFO] Sinif dagilimi        : Patojenik={n_patojenik} | Benign={n_benign}")
    print(f"[INFO] Patojenik orani       : {n_patojenik / len(y) * 100:.1f}%")
    logger.info(
        "[DATA] X=%s | Patojenik=%d | Benign=%d",
        str(X.shape), n_patojenik, n_benign,
    )

    # --- 4. scale_pos_weight hesapla ---
    spw = scale_pos_weight_hesapla(y)
    print(f"[INFO] scale_pos_weight      : {spw:.4f}")

    # --- 5. Hiperparametre optimizasyonu ---
    if _OPTUNA_VAR:
        print(f"\n[INFO] Optuna ile hiperparametre arama ({N_TRIALS} trial)...")
        logger.info("[HPO] Optuna baslatiyor | N_TRIALS=%d", N_TRIALS)

        objective = xgb_objective_olustur(X, y, spw=spw, n_splits=5)
        best_params = en_iyi_parametreleri_bul(
            study_adi=f"tulpar_{MODEL_ADI}",
            objective=objective,
            n_trials=N_TRIALS,
            seed=GLOBAL_SEED,
        )

        print(f"\n[INFO] En iyi parametreler bulundu:")
        for k, v in best_params.items():
            print(f"       {k:<25} = {v}")
        logger.info("[HPO] En iyi parametreler: %s", best_params)

    else:
        best_params = {
            k: v for k, v in VARSAYILAN_PARAMS.items()
            if k not in ("tree_method", "eval_metric", "verbosity",
                         "random_state", "n_jobs")
        }
        print("[WARN] Optuna yuklu degil — varsayilan parametreler kullaniliyor.")
        print(f"       Not: Kurulum icin 'pip install optuna' calistirin.")
        logger.warning("[HPO] Optuna bulunamadi — varsayilan parametreler aktif.")

    # --- 6. OOF egitim ---
    oof_probs, fold_metrics_list, overall_metrics = xgb_oof_egit(
        X=X,
        y=y,
        variant_ids=variant_ids,
        best_params=best_params,
        spw=spw,
        n_splits=5,
    )
    oof_f1 = overall_metrics["F1_Skoru"]

    # --- 7. OOF tahminlerini kaydet ---
    print(f"\n[OOF] OOF tahminleri kaydediliyor...")
    oof_tahminleri_kaydet(
        model_adi=MODEL_ADI,
        oof_olasiliklari=oof_probs,
        y_gercek=y,
        klasor=OOF_KLASORU,
    )

    # --- 8. Final modeli tam veri ile yeniden egit ---
    print(f"\n[TRAIN] Final model tam veri seti ile yeniden egitiliyor (N={len(y)})...")
    logger.info("[TRAIN] Final model egitimi basliyor | N=%d", len(y))

    final_params = dict(best_params)
    final_params.update({
        "tree_method":      "hist",
        "eval_metric":      "logloss",
        "verbosity":        0,
        "random_state":     GLOBAL_SEED,
        "n_jobs":           N_JOBS,
        "scale_pos_weight": spw,
        "enable_categorical": True,
    })

    model_final = XGBClassifier(**final_params)
    # Final egitimde eval_set yok — tum veri egitimde kullanilir
    model_final.fit(X, y, verbose=False)

    print(f"[TRAIN] Final model egitimi tamamlandi.")
    logger.info("[TRAIN] Final model egitimi tamamlandi.")

    # --- 9. Final modeli kaydet ---
    metadata = {
        "en_iyi_params":   best_params,
        "oof_f1":          float(oof_f1),
        "oof_roc_auc":     float(overall_metrics.get("ROC_AUC", 0.0)),
        "oof_mcc":         float(overall_metrics.get("MCC", 0.0)),
        "oof_recall":      float(overall_metrics.get("Duyarlilik_Recall", 0.0)),
        "scale_pos_weight": float(spw),
        "n_egitim":        int(len(y)),
        "n_patojenik":     int(n_patojenik),
        "n_benign":        int(n_benign),
        "veri_dosyasi":    VERI_DOSYASI,
        "model_adi":       MODEL_ADI,
    }

    modeli_kaydet(
        model=model_final,
        model_adi=f"{MODEL_ADI}_final",
        klasor=MODEL_KLASORU,
        ek_metadata=metadata,
    )

    # --- 10. SHAP analizi ---
    print(f"\n[SHAP] SHAP analizi baslatiliyor...")
    xgb_shap_kaydet(model=model_final, X=X, dosya_adi=f"{MODEL_ADI}_shap.png")

    # --- 11. Ozet rapor ---
    print("\n" + "=" * 65)
    print("  XGBoost Egitim Ozeti")
    print("=" * 65)
    print(f"  Model ADI        : {MODEL_ADI}")
    print(f"  Veri Dosyasi     : {VERI_DOSYASI}")
    print(f"  Egitim N         : {len(y)}")
    print(f"  OOF F1 Skoru     : {oof_f1:.4f}")
    print(f"  OOF ROC-AUC      : {overall_metrics.get('ROC_AUC', 0.0):.4f}")
    print(f"  OOF MCC          : {overall_metrics.get('MCC', 0.0):.4f}")
    print(f"  OOF Recall       : {overall_metrics.get('Duyarlilik_Recall', 0.0):.4f}")
    print(f"  OOF Precision    : {overall_metrics.get('Kesinlik_Precision', 0.0):.4f}")
    print(f"  scale_pos_weight : {spw:.4f}")
    print(f"  Model Kaydedildi : {MODEL_KLASORU}/{MODEL_ADI}_final.joblib")
    print(f"  OOF Kaydedildi   : {OOF_KLASORU}/{MODEL_ADI}_oof.csv")
    print(f"  SHAP Grafigi     : {SHAP_KLASORU}/{MODEL_ADI}_shap.png")
    print("=" * 65)
    print("[INFO] model_xgboost.py tamamlandi.\n")

    logger.info(
        "[DONE] XGBoost egitimi tamamlandi | OOF_F1=%.4f | OOF_AUC=%.4f",
        oof_f1, overall_metrics.get("ROC_AUC", 0.0),
    )


# ===========================================================================
# 7. GIRIS NOKTASI
# ===========================================================================

if __name__ == "__main__":
    main()
