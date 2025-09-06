# -*- coding: utf-8 -*-
# utils.py — Dosya okuma / güvenli yazma / tanı kopya teşhisleri

from __future__ import annotations
from pathlib import Path
import datetime as _dt
import pandas as pd
import numpy as np

def load_data(path: str | Path, *, sheet: str | int | None = 0) -> pd.DataFrame:
    """
    Excel (.xlsx/.xls) veya CSV dosyasını okur ve HER ZAMAN DataFrame döndürür.
    - sheet: Excel için sayfa adı veya index. Varsayılan 0 = ilk sayfa.
             Eğer None verilirse pandas dict döndürür; onu da ilk sayfayı alarak DF'e çeviririz.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {p}")

    suffix = p.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        try:
            out = pd.read_excel(p, sheet_name=sheet, engine="openpyxl")
        except Exception:
            out = pd.read_excel(p, sheet_name=sheet)
        if isinstance(out, dict):
            first_key = next(iter(out))
            return out[first_key]
        return out
    elif suffix == ".csv":
        try:
            return pd.read_csv(p)
        except Exception:
            return pd.read_csv(p, sep=";")
    else:
        raise ValueError(f"Desteklenmeyen format: {suffix}")

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

def save_dataframe_safe(
    df: pd.DataFrame,
    basepath: str | Path,
    *,
    write_excel: bool = True,
    excel_name: str = "features_processed.xlsx",
    csv_name: str = "features_processed.csv",
) -> tuple[Path, Path | None]:
    """
    DataFrame'i CSV ve (istersen) Excel olarak yazar.
    Dosya kilitli ise zaman damgalı alternatif isimle yazar.
    Dönüş: (csv_yolu, excel_yolu|None)
    """
    outdir = ensure_dir(basepath)
    csv_path = outdir / csv_name
    xls_path = outdir / excel_name if write_excel else None

    # CSV
    try:
        df.to_csv(csv_path, index=False, encoding="utf-8")
    except PermissionError:
        csv_path = outdir / f"{csv_path.stem}_{_timestamp()}{csv_path.suffix}"
        df.to_csv(csv_path, index=False, encoding="utf-8")

    # Excel
    if write_excel and xls_path is not None:
        try:
            df.to_excel(xls_path, index=False)
        except PermissionError:
            xls_path = outdir / f"{xls_path.stem}_{_timestamp()}{xls_path.suffix}"
            df.to_excel(xls_path, index=False)

    return csv_path, xls_path

# ---------------------- EDA yardımcıları ----------------------

def add_duplicate_diagnostics(df: pd.DataFrame, id_col: str = "HastaNo") -> pd.DataFrame:
    """
    Ziyaret/kopya teşhisi için ek sütunlar ekler:
      - visit_count_by_patient: aynı id_col'a sahip satır sayısı
      - dup_group_size_allcols: tam aynı satır grubunun büyüklüğü
      - is_exact_duplicate: tam kopya (True/False)
    """
    out = df.copy()
    if id_col in out.columns:
        out["visit_count_by_patient"] = out.groupby(id_col)[id_col].transform("count")
    else:
        out["visit_count_by_patient"] = np.nan

    # tüm sütunlar üzerinden tam kopya grubu
    # (stringleştirip hash almak format farklarını yumuşatır)
    hashed = pd.util.hash_pandas_object(out.astype(str), index=False)
    out["_dup_group_id_allcols"] = hashed
    out["dup_group_size_allcols"] = out.groupby("_dup_group_id_allcols")["_dup_group_id_allcols"].transform("count")

    out["is_exact_duplicate"] = out.duplicated(keep=False).astype("uint8")
    return out
