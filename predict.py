"""
predict.py
----------
Uçtan uca pipeline:
  1) Veriyi yükle ve temizle
  2) Maç-öncesi özellikleri üret (features.py)
  3) Zamana göre eğitim/test ayır (rastgele DEĞİL!)
  4) Lojistik Regresyon + Rastgele Orman eğit
  5) Basit referans (baseline) modellerle karşılaştır
  6) Sonuçları ve grafikleri kaydet

Çalıştırma:  python predict.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # ekransız ortamda dosyaya çizim
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)

from features import build_features, FORM_WINDOW

DATA_PATH = "data_results.csv"
OUT_DIR = "outputs"
TRAIN_START = "1992-01-01"   # Şampiyonlar Ligi (grup aşaması) dönemi; öncesi Elo ısınması
TEST_START = "2010-01-01"    # 2010 ve sonrası test
FEATURES = ["elo_home", "elo_away", "elo_diff",
            "home_form_pts", "away_form_pts", "form_diff",
            "home_gf", "home_ga", "away_gf", "away_ga",
            "neutral", "experience"]
sns.set_theme(style="whitegrid")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["home_score", "away_score"])
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1-2) Yükle + özellik üret
    df = load_data(DATA_PATH)
    print(f"Toplam maç: {len(df):,}  ({df.date.min().date()} → {df.date.max().date()})")
    data = build_features(df)

    # Modelleme verisi: Elo olgunlaştıktan sonra + yeterince maç oynamış takımlar
    model_df = data[(data.date >= TRAIN_START) & (data.experience >= FORM_WINDOW)].copy()
    model_df = model_df.dropna(subset=FEATURES)

    # 3) ZAMANA göre ayır (geçmişle eğit, gelecekte test et)
    train = model_df[model_df.date < TEST_START]
    test = model_df[model_df.date >= TEST_START]
    X_train, y_train = train[FEATURES], train["result"]
    X_test, y_test = test[FEATURES], test["result"]
    print(f"Eğitim: {len(train):,} maç | Test: {len(test):,} maç")
    print("Sınıf dağılımı (test):", dict(y_test.value_counts()))

    results = {}

    # --- Baseline 1: her zaman 'ev sahibi kazanır' de ---
    base_home = np.full(len(y_test), "H")
    results["Baseline (hep ev sahibi)"] = (
        accuracy_score(y_test, base_home),
        f1_score(y_test, base_home, average="macro", labels=["H", "D", "A"]))

    # --- Baseline 2: sadece Elo'ya bak (yüksek Elo kazanır) ---
    base_elo = np.where(
        test.elo_home.values + (1 - test.neutral.values) * 65 >= test.elo_away.values,
        "H", "A")
    results["Baseline (sadece Elo)"] = (
        accuracy_score(y_test, base_elo),
        f1_score(y_test, base_elo, average="macro", labels=["H", "D", "A"]))

    # --- Model 1: Lojistik Regresyon (ölçekleme şart) ---
    logit = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=1.0))
    logit.fit(X_train, y_train)
    pred_lr = logit.predict(X_test)
    results["Lojistik Regresyon"] = (
        accuracy_score(y_test, pred_lr),
        f1_score(y_test, pred_lr, average="macro", labels=["H", "D", "A"]))

    # --- Model 2: Rastgele Orman ---
    rf = RandomForestClassifier(n_estimators=400, max_depth=12,
                                min_samples_leaf=20, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    results["Rastgele Orman"] = (
        accuracy_score(y_test, pred_rf),
        f1_score(y_test, pred_rf, average="macro", labels=["H", "D", "A"]))

    # --- Sonuç tablosu ---
    print("\n=== MODEL KARŞILAŞTIRMASI ===")
    print(f"{'Model':<28}{'Doğruluk':>10}{'Makro F1':>10}")
    for name, (acc, f1) in results.items():
        print(f"{name:<28}{acc:>9.1%}{f1:>10.3f}")

    print("\n=== Rastgele Orman detay raporu ===")
    print(classification_report(y_test, pred_rf, labels=["H", "D", "A"],
                                target_names=["Ev sahibi", "Beraberlik", "Deplasman"]))

    # ---------- GRAFİKLER ----------
    # 1) Sonuç dağılımı (futbolda ev sahibi avantajını gösterir)
    plt.figure(figsize=(6, 4))
    order = ["H", "D", "A"]
    counts = data["result"].value_counts().reindex(order)
    labels = ["Ev sahibi", "Beraberlik", "Deplasman"]
    sns.barplot(x=labels, y=counts.values, hue=labels, legend=False,
                palette=["#2C5F5A", "#9AA7A5", "#B5651D"])
    plt.title("Tüm maçlarda sonuç dağılımı")
    plt.ylabel("Maç sayısı")
    for i, v in enumerate(counts.values):
        plt.text(i, v, f"{v/counts.sum():.0%}", ha="center", va="bottom")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/01_sonuc_dagilimi.png", dpi=130); plt.close()

    # 2) Elo farkı vs gerçek kazanma oranı (özelliğin sinyalini gösterir)
    tmp = model_df.copy()
    tmp["elo_bin"] = pd.cut(tmp.elo_diff, bins=[-1000, -200, -75, 75, 200, 1000],
                            labels=["<-200", "-200..-75", "-75..75", "75..200", ">200"])
    win_rate = tmp.groupby("elo_bin", observed=True)["result"].apply(lambda s: (s == "H").mean())
    plt.figure(figsize=(6, 4))
    sns.barplot(x=win_rate.index.astype(str), y=win_rate.values, color="#2C5F5A")
    plt.title("Elo farkına göre ev sahibinin kazanma oranı")
    plt.xlabel("Elo farkı (ev - deplasman)"); plt.ylabel("Ev sahibi kazanma oranı")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/02_elo_vs_kazanma.png", dpi=130); plt.close()

    # 3) Karışıklık matrisi (en iyi model)
    cm = confusion_matrix(y_test, pred_rf, labels=["H", "D", "A"])
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="BuGn",
                xticklabels=["Ev", "Berabere", "Deplasman"],
                yticklabels=["Ev", "Berabere", "Deplasman"])
    plt.title("Karışıklık Matrisi — Rastgele Orman")
    plt.xlabel("Tahmin"); plt.ylabel("Gerçek")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/03_karisiklik_matrisi.png", dpi=130); plt.close()

    # 4) Özellik önemleri
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(6, 4.5))
    sns.barplot(x=imp.values, y=imp.index, color="#2C5F5A")
    plt.title("Rastgele Orman — Özellik Önemleri")
    plt.xlabel("Önem"); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_ozellik_onemleri.png", dpi=130); plt.close()

    print(f"\nGrafikler '{OUT_DIR}/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
