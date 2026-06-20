"""
download_data.py
----------------
Avrupa Şampiyonlar Ligi (European Cup / Champions League) maç sonuçlarını
1955'ten 2016'ya kadar indirir ve tek bir temiz CSV'ye dönüştürür.
Kaynak: footballcsv/europe-champions-league (GitHub, kamuya açık veri).

Ham format dağınık (takım adlarında "› ülke (leg)" eki, tarih "(Tue) 30 Jun 2015"
biçiminde, skor "2-1" şeklinde). Burada hepsini standart şemaya çeviriyoruz:
date, home_team, away_team, home_score, away_score, neutral, stage.

Çalıştırma:  python download_data.py
"""
import re
import io
import json
import urllib.request
import pandas as pd

API = "https://api.github.com/repos/footballcsv/europe-champions-league/contents/"
RAW = "https://raw.githubusercontent.com/footballcsv/europe-champions-league/master/{season}/champs.csv"
OUT = "data_results.csv"


def clean_team(s: str) -> str:
    s = str(s).split("›")[0]            # "Real Madrid › ESP (1)" -> "Real Madrid "
    s = re.sub(r"\(\d+\)\s*$", "", s)   # sondaki leg numarasını sil
    return s.strip()


def parse_date(s: str):
    m = re.search(r"(\d{1,2} \w{3} \d{4})", str(s))
    return pd.to_datetime(m.group(1), format="%d %b %Y", errors="coerce") if m else pd.NaT


def parse_season(season: str) -> pd.DataFrame | None:
    try:
        raw = urllib.request.urlopen(RAW.format(season=season)).read().decode("utf-8")
    except Exception:
        return None
    df = pd.read_csv(io.StringIO(raw))
    if "Team 1" not in df.columns:
        return None

    out = pd.DataFrame()
    out["date"] = df["Date"].map(parse_date)
    out["home_team"] = df["Team 1"].map(clean_team)
    out["away_team"] = df["Team 2"].map(clean_team)
    ft = df["FT"].astype(str).str.extract(r"^(\d+)-(\d+)$")
    out["home_score"] = pd.to_numeric(ft[0], errors="coerce")
    out["away_score"] = pd.to_numeric(ft[1], errors="coerce")
    out["stage"] = df.get("Round", "").astype(str)
    # Sadece final tarafsız sahada oynanır; iki ayaklı turlar ev-deplasmandır
    out["neutral"] = df.get("Round", "").astype(str).str.strip().str.fullmatch("Final").fillna(False)
    out["season"] = season
    return out.dropna(subset=["date", "home_score", "away_score"])


def main():
    # Sezonlar sabit aralık (1955-56 → 2015-16); API'ye gerek yok
    seasons = [f"{y}-{(y + 1) % 100:02d}" for y in range(1955, 2016)]
    print(f"{len(seasons)} sezon işlenecek...")

    frames = []
    for s in seasons:
        d = parse_season(s)
        if d is not None and len(d):
            frames.append(d)
            print(f"  {s}: {len(d):>4} maç")

    full = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    full.to_csv(OUT, index=False)
    print(f"\nToplam {len(full):,} maç → {OUT}")


if __name__ == "__main__":
    main()
