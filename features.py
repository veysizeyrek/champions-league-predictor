"""
features.py
-----------
Maç-öncesi (leakage-free) özellik üretimi.

Buradaki TEK ve EN ÖNEMLİ kural: bir maç için ürettiğimiz her özellik,
yalnızca o maçtan ÖNCE oynanmış maçların bilgisini kullanır. Veriyi tarihe
göre sıralayıp tek geçişte ilerleriz: önce o anki durumu (Elo, form) okuruz,
SONRA maç sonucunu işleyip durumu güncelleriz. Böylece model asla
"geleceği görmüş" olmaz.
"""

from collections import defaultdict, deque
import numpy as np
import pandas as pd

# --- Elo ayarları ---
BASE_ELO = 1500.0     # her takım buradan başlar
K = 30.0              # güncelleme hızı (yüksek K = sonuçlara daha hızlı tepki)
HOME_ADV = 65.0       # ev sahibi avantajı (Elo puanı cinsinden), nötr sahada 0
FORM_WINDOW = 5       # son kaç maça bakılacağı


def _goal_diff_multiplier(goal_diff: int) -> float:
    """Farklı skorlu galibiyetler Elo'yu daha çok değiştirsin (futbol Elo standardı)."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8.0  # 3+ gol farkında giderek artar


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Girdi: ham maç tablosu (date, home_team, away_team, home_score,
           away_score, neutral...). Tarihe göre sıralı olmalı.
    Çıktı: her maç için maç-öncesi özelliklerin eklendiği yeni tablo.
    """
    df = df.sort_values("date").reset_index(drop=True)

    # Takım bazlı durum: anlık Elo ve son N maçın kaydı
    elo = defaultdict(lambda: BASE_ELO)
    form_pts = defaultdict(lambda: deque(maxlen=FORM_WINDOW))   # son maç puanları (3/1/0)
    form_gf = defaultdict(lambda: deque(maxlen=FORM_WINDOW))    # attığı goller
    form_ga = defaultdict(lambda: deque(maxlen=FORM_WINDOW))    # yediği goller
    games_played = defaultdict(int)

    rows = []
    for r in df.itertuples(index=False):
        h, a = r.home_team, r.away_team
        neutral = bool(r.neutral)

        # --- 1) MAÇTAN ÖNCEKİ durumu özellik olarak yaz ---
        eh, ea = elo[h], elo[a]
        hp = np.mean(form_pts[h]) if form_pts[h] else np.nan
        ap = np.mean(form_pts[a]) if form_pts[a] else np.nan
        rows.append({
            "elo_home": eh,
            "elo_away": ea,
            "elo_diff": eh - ea,
            "home_form_pts": hp,
            "away_form_pts": ap,
            "form_diff": (hp - ap) if (form_pts[h] and form_pts[a]) else np.nan,
            "home_gf": np.mean(form_gf[h]) if form_gf[h] else np.nan,
            "home_ga": np.mean(form_ga[h]) if form_ga[h] else np.nan,
            "away_gf": np.mean(form_gf[a]) if form_gf[a] else np.nan,
            "away_ga": np.mean(form_ga[a]) if form_ga[a] else np.nan,
            "neutral": int(neutral),
            "experience": min(games_played[h], games_played[a]),  # her iki takım da yeterince maç oynamış mı
        })

        # --- 2) Maç sonucunu hesapla ---
        hs, as_ = r.home_score, r.away_score
        if hs > as_:
            s_home, res = 1.0, "H"      # ev sahibi galip
        elif hs < as_:
            s_home, res = 0.0, "A"      # deplasman galip
        else:
            s_home, res = 0.5, "D"      # beraberlik

        # --- 3) Elo güncelle (beklenen vs. gerçek) ---
        adv = 0.0 if neutral else HOME_ADV
        exp_home = 1.0 / (1.0 + 10 ** ((ea - (eh + adv)) / 400.0))
        k_eff = K * _goal_diff_multiplier(hs - as_)
        delta = k_eff * (s_home - exp_home)
        elo[h] = eh + delta
        elo[a] = ea - delta

        # --- 4) Form güncelle ---
        form_pts[h].append(3 if res == "H" else 1 if res == "D" else 0)
        form_pts[a].append(3 if res == "A" else 1 if res == "D" else 0)
        form_gf[h].append(hs); form_ga[h].append(as_)
        form_gf[a].append(as_); form_ga[a].append(hs)
        games_played[h] += 1; games_played[a] += 1

    feat = pd.DataFrame(rows, index=df.index)
    out = pd.concat([df.drop(columns=["neutral"]), feat], axis=1)  # int 'neutral' özellikten gelir
    out["result"] = np.where(out.home_score > out.away_score, "H",
                      np.where(out.home_score < out.away_score, "A", "D"))
    return out
