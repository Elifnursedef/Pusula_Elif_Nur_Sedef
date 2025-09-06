# -*- coding: utf-8 -*-
# preprocess.py — Temel temizlik + özellik çıkarımı + CLI (no-leak güncellendi)

from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional
import importlib
import re
import json
import argparse
import pandas as pd
import numpy as np

from .utils import load_data, ensure_dir, save_dataframe_safe

LEAKAGE_BLOCKLIST = {"TedaviSuresi_num", "HastaNo"}  # X'ten düşülecek kolonlar (varsa)

# -------------------------- Temel Temizlik --------------------------
def to_numeric_from_text(s: pd.Series, pat: str = r"(\d+)") -> pd.Series:
    """Metin içindeki sayıları yakalayıp sayısal seriye çevirir (yakalanamazsa NaN)."""
    return pd.to_numeric(s.astype(str).str.extract(pat)[0], errors="coerce")

def run_preprocessing_pipeline(df: pd.DataFrame, *, deduplicate: bool = False) -> pd.DataFrame:
    """
    - 'TedaviSuresi' -> 'TedaviSuresi_num' (sayı)
    - 'UygulamaSuresi' -> 'UygulamaSuresi_min' (dakika)
    - Object kolonlarda çoklu boşlukları sadele (NaN'lere dokunma)
    - deduplicate=True ise TAM satır kopyalarını kaldırır (varsayılan False)
    """
    out = df.copy()

    if "TedaviSuresi" in out.columns and "TedaviSuresi_num" not in out.columns:
        out["TedaviSuresi_num"] = to_numeric_from_text(out["TedaviSuresi"], r"(\d+)")
    if "UygulamaSuresi" in out.columns and "UygulamaSuresi_min" not in out.columns:
        out["UygulamaSuresi_min"] = to_numeric_from_text(out["UygulamaSuresi"], r"(\d+)")

    obj_cols = out.select_dtypes(include=["object"]).columns
    for c in obj_cols:
        s = out[c]
        mask = s.notna()
        out.loc[mask, c] = (
            s[mask].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        )

    if deduplicate:
        out = out.drop_duplicates(ignore_index=True)

    return out

# ----------------------------- Kısa Çağrı -----------------------------
def run_preprocess(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    topk: int | Dict[str, int] | str = "auto",   # int | dict | "auto"
    scaler: Optional[str] = None,                # None | "standard" | "minmax"
    clip_k: float = 1.5,                         # (sayısal winsorization) — features içinde kullanılıyor
    save_excel: bool = True,
    deduplicate: bool = False,
    # "auto" için hassasiyetler
    auto_topk_coverage: float = 0.98,
    auto_topk_min_count: int = 3,
    auto_topk_cap: int = 5000,
    ohe_min_count: Optional[int] = None,         # yeni: kategoriklerde rare-cap
) -> pd.DataFrame:
    """
    Excel/CSV'yi oku -> temel temizlik -> özellikleri çıkar -> processed'e kaydet.
    Dönüş: sızıntıdan arındırılmış özellik matrisi (DataFrame).
    Ek artefaktlar: y ve groups CSV olarak yazılır (varsa).
    """
    input_path = Path(input_path)
    output_dir = ensure_dir(output_dir)

    # 1) Oku
    raw = load_data(input_path)
    raw_n = len(raw)

    # 2) Temizle
    df = run_preprocessing_pipeline(raw, deduplicate=deduplicate)
    if len(df) != raw_n and not deduplicate:
        print(f"[UYARI] satır sayısı değişti: RAW={raw_n} -> CLEAN={len(df)}")

    # 3) features modülünü (en güncel haliyle) al
    features_mod = importlib.import_module("src.features")
    importlib.reload(features_mod)
    run_features = getattr(features_mod, "run_features")
    suggest_topk = getattr(features_mod, "suggest_topk")

    # 4) Top-K haritasını hazırla
    ml_cols = [c for c in ["KronikHastalik", "Alerji", "Tanilar", "UygulamaYerleri"] if c in df.columns]
    if isinstance(topk, str) and topk.lower() == "auto":
        kmap = suggest_topk(
            df, ml_cols,
            coverage=auto_topk_coverage,
            min_count=auto_topk_min_count,
            cap=auto_topk_cap,
        )
    elif isinstance(topk, int):
        kmap = {c: int(topk) for c in ml_cols}
    elif isinstance(topk, dict):
        kmap = {k: int(v) for k, v in topk.items() if k in ml_cols}
    else:
        raise ValueError("topk 'auto' | int | dict olmalıdır.")

    # 5) Özellik matrisi (geçici X_full)
    scale = "none" if scaler is None else scaler  # arayüz uyumu
    X_full = run_features(df, topk_map=kmap, scale=scale, iqr_k=clip_k, ohe_min_count=ohe_min_count)

    # 6) Sızıntı ve kimlik kolonlarını X'ten düş (varsa)
    drop_now = [c for c in LEAKAGE_BLOCKLIST if c in X_full.columns]
    if drop_now:
        print(f"[NO-LEAK] X'ten düşülen kolonlar: {drop_now}")
    X = X_full.drop(columns=drop_now, errors="ignore")

    # 7) y ve groups çıktıları (varsa)
    y_df = None
    grp_df = None
    if "TedaviSuresi_num" in df.columns:
        y_df = pd.DataFrame({"y": df["TedaviSuresi_num"]})
        save_dataframe_safe(
            y_df, output_dir, write_excel=False,
            excel_name="__skip__.xlsx", csv_name="target_y_TedaviSuresi_num.csv"
        )
    if "HastaNo" in df.columns:
        grp_df = pd.DataFrame({"group": df["HastaNo"]})
        save_dataframe_safe(
            grp_df, output_dir, write_excel=False,
            excel_name="__skip__.xlsx", csv_name="groups_HastaNo.csv"
        )

    # 8) Özellikleri yaz (sızıntısız)
    save_dataframe_safe(
        X,
        output_dir,
        write_excel=save_excel,
        excel_name="features_processed.xlsx",
        csv_name="features_processed.csv",
    )

    # (Opsiyonel) debug amaçlı tam matrisi de bırakmak istersen:
    # save_dataframe_safe(X_full, output_dir, write_excel=False,
    #                     excel_name="__skip__.xlsx", csv_name="features_full_debug.csv")

    return X

# ----------------------------- CLI -----------------------------
def _parse_topk_arg(arg: str) -> int | Dict[str, int] | str:
    """
    --topk 'auto' | '200' | '{"Tanilar": 250, "Alerji": 100}'
    """
    if arg.lower() == "auto":
        return "auto"
    try:
        return int(arg)
    except ValueError:
        try:
            obj = json.loads(arg)
            if not isinstance(obj, dict):
                raise ValueError
            return {str(k): int(v) for k, v in obj.items()}
        except Exception as e:
            raise argparse.ArgumentTypeError(
                "--topk değeri 'auto' | <int> | JSON dict olmalı, örn: '{\"Tanilar\": 250, \"Alerji\": 120}'"
            )

def main():
    ap = argparse.ArgumentParser(description="Pusula Case — Preprocess & Feature Extraction")
    ap.add_argument("--in", dest="inp", required=True, help="Girdi yol (Excel/CSV)")
    ap.add_argument("--out", dest="out", required=True, help="Çıktı klasörü (örn. data/processed)")
    ap.add_argument("--topk", type=_parse_topk_arg, default="auto", help="auto | <int> | JSON dict")
    ap.add_argument("--scaler", choices=["none", "standard", "minmax"], default="none", help="Sayısal ölçekleme")
    ap.add_argument("--clip-k", type=float, default=1.5, help="IQR winsorization katsayısı")
    ap.add_argument("--no-excel", action="store_true", help="Excel yazmayı kapatır")
    ap.add_argument("--dedup", action="store_true", help="Tam tekrar satırları kaldır")
    ap.add_argument("--ohe-min-count", type=int, default=None, help="Kategorik rare-cap min frekans")
    args = ap.parse_args()

    X = run_preprocess(
        input_path=args.inp,
        output_dir=args.out,
        topk=args.topk,
        scaler=None if args.scaler == "none" else args.scaler,
        clip_k=args.clip_k,
        save_excel=not args.no_excel,
        deduplicate=args.dedup,
        ohe_min_count=args.ohe_min_count,
    )
    print(f"[OK] Özellik matrisi: {X.shape[0]}x{X.shape[1]} => {Path(args.out).resolve()}")

if __name__ == "__main__":
    main()
