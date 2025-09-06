# -*- coding: utf-8 -*-
# features.py — Özellik üretimi (güvenli kanonizasyon + opsiyonel rare-cap)

from __future__ import annotations
from typing import Dict, List, Optional
from collections import Counter
import re, unicodedata
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# =========================
# 1) Metin Normalizasyonu
# =========================
def _normalize_text(s: object) -> str:
    """Türkçe güvenli normalize + casefold + boşluk sadeleştirme."""
    if s is None:
        return ""
    t = unicodedata.normalize("NFKC", str(s)).casefold()
    t = t.replace("\u0307", "")  # 'i̇' -> 'i'
    t = re.sub(r"\s+", " ", t).strip()
    return t

# ================================================
# 2) TedaviAdi kanonizasyonu + yan/evre/bölge ayır
# ================================================
_TEDAVI_RULES = [
    (r"\bimpi?ng?e?men?t\b", "impingement"),
    (r"\böçb\b|ön\s*çapraz\s*bağ|on\s*capraz\s*bag", "on_capraz_bag"),
    (r"plantar\s*fasi?it", "plantar_fasiit"),
    (r"kondromal[ae]zi?\s*patella", "kondromalazi_patella"),
]
_SIDE_PATTERNS = {
    "sag": r"\bsa[ğg]\b|\bsa[ğg]\s+(omuz|diz|kal[cç]a|dirsek|el|ayak)\b",
    "sol": r"\bsol\b|\bsol\s+(omuz|diz|kal[cç]a|dirsek|el|ayak)\b",
    "bilateral": r"\bbilat(eral)?\b|bilar?teral|bialetarl|bilarteral",
}
_PHASE_PATTERNS = {
    "postop": r"\bpost\s*op\b|postop(eratif)?",
    "preop": r"\bpre\s*op\b|preop(eratif)?",
    "rehab": r"\breh(ab|abilitasyon)\b|rehabilitasyonu|rehabilitasyon( program[ıi])?",
    "izometrik": r"\bizometrik\b",
}
_REGION_PATTERNS = {
    "omuz": r"\bomuz\b|rotator\s*k[əe]f|impingement",
    "diz": r"\bdiz\b|gonartroz|menisk(u|ü)s",
    "kalca": r"\bkal[cç]a\b|koksartroz|labrum",
    "dirsek": r"\bdirsek\b|epikondilit",
    "el_bilegi": r"\bel\s*bile[ğg]i\b|tfcc|karpal|scaphoid",
    "ayak_bilegi": r"\bayak\s*bile[ğg]i\b|malleol|metatars|plantar|aşil|asil",
    "servikal": r"\bservika[l]\b",
    "lumbal": r"\blumb(al|osakral)\b|\bbel\b|siyatalji|radikulopati",
    "torakal": r"\btorakal\b|dorsalji|s[ıi]rt\b",
}

def _strip_patterns(text: str, patterns: List[str]) -> str:
    s = text
    for pat in patterns:
        s = re.sub(pat, " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _canonicalize_tedavi(text: str) -> str:
    """Tedavi adındaki yazım varyantlarını sıkılaştır; çöp işaretleri temizle."""
    t = _normalize_text(text)
    # ayraç/noktalama sadeleştirme
    t = re.sub(r"[,_;/|]+", " ", t)
    t = re.sub(r"[+×\-\–\—]+", " ", t)
    t = re.sub(r"[(){}\[\].,:;!?%&'/\\]", " ", t)
    # tek başına rakam/ek numaraları at
    t = re.sub(r"[\-\–\—]\s*\d{1,2}\b", " ", t)
    t = re.sub(r"\b\d{1,2}\b", " ", t)
    # sık yazım hataları (ağrı)
    t = re.sub(r"ağrs[ıi]+", "ağrısı", t)
    t = re.sub(r"ağr[ıi]s[ıi]+", "ağrısı", t)
    t = re.sub(r"agris[ıi]+", "ağrısı", t)
    t = re.sub(r"\bagri\b", "ağrı", t)
    t = re.sub(r"\beklem\s+ağr[ıi]s[ıi]\b", "eklem ağrısı", t)
    for pat, repl in _TEDAVI_RULES:
        t = re.sub(pat, repl, t)
    return re.sub(r"\s+", " ", t).strip()

def _clean_base_label(base: str) -> str:
    """Kalan etiket çok kısa/çöp ise boş yap."""
    s = base.strip()
    s = re.sub(r"[+×\-\–\—]+", " ", s)
    s = re.sub(r"[(){}\[\].,:;!?%&'/\\]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    garbage = {"", "x", "xx", "xxx", "deneme", "test", "op", "reh", "ftr", "+", "-", "1", "2", "3"}
    if s in garbage:
        return ""
    if not re.search(r"[a-zçğıöşü]", s):
        return ""
    if len(s) <= 1:
        return ""
    return s

def _parse_tedavi(text: str):
    """
    - base: yan/evre çıkarılır; BÖLGE KALIR (ör. 'kalça ağrısı', 'trokanterik bursit')
    - yan/evre/bölge bayrakları ayrı sütunlar içindir
    """
    t = _canonicalize_tedavi(text)

    # bayraklar
    attrs = {}
    for k, pat in _SIDE_PATTERNS.items():
        attrs[f"side_{k}"] = 1 if re.search(pat, t) else 0
    for k, pat in _PHASE_PATTERNS.items():
        attrs[f"phase_{k}"] = 1 if re.search(pat, t) else 0
    for k, pat in _REGION_PATTERNS.items():
        attrs[f"region_{k}"] = 1 if re.search(pat, t) else 0

    # base: sadece side+phase çıkar (region kalsın)
    base = _strip_patterns(t, list(_SIDE_PATTERNS.values()) + list(_PHASE_PATTERNS.values()))
    # genel kelimeleri törpüle
    base = _strip_patterns(base, [r"\bprogram[ıi]\b", r"\begzersiz(leri)?\b", r"\breh(ab|abilitasyon)\b"])

    # dil düzeltmesi
    if base.startswith("ağrısı "):
        rest = base[len("ağrısı "):].strip()
        if rest:
            base = f"{rest} ağrısı"
    if base == "ağrısı":
        order = ["omuz", "diz", "kalca", "dirsek", "el_bilegi", "ayak_bilegi", "servikal", "lumbal", "torakal"]
        for r in order:
            if attrs.get(f"region_{r}") == 1:
                base = f"{r} ağrısı"
                break

    base = _clean_base_label(base)
    return base, attrs

# ===================================
# 3) Tanı kanonizasyonu (hafif kurallar)
# ===================================
_DIAG_CANON_RULES = [
    (r"\bfibromya?lji\b", "fibromiyalji"),
    (r"\bmenisku[sş]\s*y[ıi]rt[ıi]g[ıi]\b", "meniskus_yirtigi"),
    (r"\bradik[uü]lopati\b", "radikulopati"),
    (r"\b(lateral\s*epikondil[itı]|teni[sş](ci|çi)\s*dirsek[ei])\b", "lateral_epikondilit"),
    (r"\bgonartroz\b.*", "gonartroz"),
    (r"\bdorsalji\b", "dorsalji"),
    (r"\bservika[l]\b(\s*b[öo]lge)?", "servikal"),
    (r"\bservikotorasik\b(\s*b[öo]lge)?", "servikotorasik"),
    (r"\blumbosakral\b(\s*b[öo]lge)?", "lumbosakral"),
    (r"\bboyun\s*a[ğg]r[ıi]s[ıi]\b", "boyun_agri"),
    (r"\beklem\s*a[ğg]r[ıi]s[ıi]\b", "eklem_agri"),
    (r"\bekstremite\s*a[ğg]r[ıi]s[ıi]\b", "ekstremite_agri"),
    (r"\bomuz.*impingement|omuzun\s*darbe\s*sendromu", "omuz_impingement"),
    (r"\binte?rverte?bral\s*d[ıi]sk\s*bozukluklar[ıi]", "intervertebral_disk_bozukluklari"),
]
def _canonicalize_diag(token: str) -> str:
    t = _normalize_text(token)
    for pat, repl in _DIAG_CANON_RULES:
        if re.search(pat, t):
            return repl
    return t

# ==================================
# 4) Multi-label yardımcıları
# ==================================
def _split_multilabel(cell: object, noise: set | None = None, canon=None) -> List[str]:
    if cell is None:
        return []
    s = _normalize_text(cell)
    if not s:
        return []
    for ch in [";", "|", "/"]:
        s = s.replace(ch, ",")
    toks = [t.strip() for t in s.split(",") if t.strip()]

    base_noise = {
        "-", "_", "—", "–", ".", "*", "?",
        "none", "null", "nan", "n/a", "na", "empty",
        "yok", "yoktur", "boş", "bos", "bilinmiyor", "bilinmeyen",
        "unknown", "unspecified",
    }
    if noise:
        base_noise |= set(noise)

    toks = [t for t in toks if t not in base_noise]
    if canon is not None:
        toks = [canon(t) for t in toks]

    seen, out = set(), []
    for t in toks:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out

def _build_topk_vocab(series: pd.Series, k: int = 20, noise: set | None = None, canon=None) -> List[str]:
    cnt = Counter()
    for cell in series.fillna("").astype(str):
        cnt.update(_split_multilabel(cell, noise=noise, canon=canon))
    return [w for w, _ in cnt.most_common(int(k))]

def _multilabel_binarize(
    series: pd.Series,
    vocab: List[str],
    prefix: str,
    noise: set | None = None,
    canon=None,
    unknown: set | None = None,   # belirsiz etiket kümesi
) -> pd.DataFrame:
    vocab = list(dict.fromkeys(vocab))
    vocab_set = set(vocab)
    rows, unk_counts = [], []

    for cell in series.fillna("").astype(str):
        tokens = _split_multilabel(cell, noise=noise, canon=canon)
        row = {f"{prefix}__{tok}": 0 for tok in vocab}
        other = 0
        unk = 0
        for t in tokens:
            if unknown and t in unknown:
                unk += 1
            elif t in vocab_set:
                row[f"{prefix}__{t}"] = 1
            else:
                other += 1
        row[f"{prefix}__other_count"] = other
        rows.append(row)
        unk_counts.append(unk)

    df = pd.DataFrame(rows, index=series.index)
    ind_cols = [c for c in df.columns if c.startswith(f"{prefix}__") and not c.endswith(("__other_count", "__unknown_count"))]
    if ind_cols:
        df[ind_cols] = df[ind_cols].astype("uint8")

    df[f"{prefix}__is_missing"] = series.isna().astype("uint8").values
    df[f"{prefix}__has_any"] = (df[ind_cols].sum(axis=1) > 0).astype("uint8") if ind_cols else pd.Series(0, index=series.index, dtype="uint8")
    df[f"{prefix}__unknown_count"] = np.array(unk_counts, dtype=np.int16)
    df[f"{prefix}__has_unknown"] = (df[f"{prefix}__unknown_count"] > 0).astype("uint8")
    return df

# ===========================
# 5) Sayısal yardımcıları
# ===========================
def _iqr_winsorize(df_num: pd.DataFrame, iqr_k: float = 1.5) -> pd.DataFrame:
    clipped = df_num.copy()
    for col in df_num.columns:
        s = df_num[col].astype(float)
        q1 = np.nanpercentile(s, 25)
        q3 = np.nanpercentile(s, 75)
        iqr = q3 - q1
        low = q1 - iqr_k * iqr
        high = q3 + iqr_k * iqr
        clipped[col] = np.clip(s, low, high)
    return clipped

# =======================================
# 6) Kategorik -> OHE (TedaviAdi özel)
# =======================================
def _one_hot_with_missing(df_cat: pd.DataFrame, prefix_sep: str = "__", min_count: Optional[int] = None) -> pd.DataFrame:
    parts, extras = [], []
    for col in df_cat.columns:
        s = df_cat[col]
        if col.lower() == "tedaviadi":
            base_vals, attr_rows = [], []
            for val in s:
                if pd.isna(val):
                    base_vals.append(pd.NA)
                    attr_rows.append(None)
                else:
                    base, attrs = _parse_tedavi(val)
                    base_vals.append(base if base else pd.NA)
                    attr_rows.append(attrs)
            base_series = pd.Series(base_vals, index=s.index, name=col)
            miss = s.isna().astype("uint8").rename(f"{col}{prefix_sep}is_missing")
            # rare-cap (opsiyonel)
            s_cap = base_series
            if min_count is not None:
                vc = s_cap.value_counts(dropna=True)
                keep = set(vc[vc >= int(min_count)].index.astype(str))
                s_cap = s_cap.where(s_cap.isna() | s_cap.astype(str).isin(keep), "__rare__")
            dummies = pd.get_dummies(s_cap, prefix=f"{col}", prefix_sep=prefix_sep, dummy_na=False, dtype=np.uint8)
            parts.append(pd.concat([dummies, miss], axis=1))

            if any(r is not None for r in attr_rows):
                attr_df = pd.DataFrame([{k: v for k, v in (row or {}).items()} for row in attr_rows],
                                       index=s.index).fillna(0).astype("uint8")
                if not attr_df.empty:
                    side = [c for c in attr_df.columns if c.startswith("side_")]
                    phase = [c for c in attr_df.columns if c.startswith("phase_")]
                    region = [c for c in attr_df.columns if c.startswith("region_")]
                    if side:
                        attr_df.rename(columns={c: f"TedaviSide{prefix_sep}{c.split('_', 1)[1]}" for c in side}, inplace=True)
                    if phase:
                        attr_df.rename(columns={c: f"TedaviPhase{prefix_sep}{c.split('_', 1)[1]}" for c in phase}, inplace=True)
                    if region:
                        attr_df.rename(columns={c: f"TedaviRegion{prefix_sep}{c.split('_', 1)[1]}" for c in region}, inplace=True)
                    extras.append(attr_df)
        else:
            s_norm = s.where(s.isna(), s.map(_normalize_text)).replace({"": pd.NA})
            miss = s.isna().astype("uint8").rename(f"{col}{prefix_sep}is_missing")
            # rare-cap (opsiyonel)
            s_cap = s_norm
            if min_count is not None:
                vc = s_cap.value_counts(dropna=True)
                keep = set(vc[vc >= int(min_count)].index.astype(str))
                s_cap = s_cap.where(s_cap.isna() | s_cap.astype(str).isin(keep), "__rare__")
            dummies = pd.get_dummies(s_cap, prefix=f"{col}", prefix_sep=prefix_sep, dummy_na=False, dtype=np.uint8)
            parts.append(pd.concat([dummies, miss], axis=1))

    out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df_cat.index)
    if extras:
        out = pd.concat([out] + extras, axis=1)
    return out

# ==========================================================
# 7) Otomatik Top-K önerisi (run_preprocess(topk="auto"))
# ==========================================================
def suggest_topk(
    df: pd.DataFrame,
    cols: List[str],
    *,
    coverage: float = 0.95,
    min_count: int = 12,
    cap: int = 300,
) -> Dict[str, int]:
    """
    Her multi-label kolon için kümülatif ≥ coverage kapsama sağlayan en küçük K’yi önerir.
    min_count altındaki etiketleri sözlüğe almaz; K'yi cap ile sınırlar.
    """
    out: Dict[str, int] = {}
    for col in cols:
        if col not in df:
            continue
        cnt = Counter()
        canon = _canonicalize_diag if col == "Tanilar" else None
        for cell in df[col].dropna().astype(str):
            cnt.update(_split_multilabel(cell, noise=None, canon=canon))
        if not cnt:
            out[col] = 0
            continue

        items = [(t, c) for t, c in cnt.most_common() if c >= min_count]
        total = sum(c for _, c in items) or 1
        run = k = 0
        for _, c in items:
            run += c
            k += 1
            if run / total >= coverage:
                break
        out[col] = min(k, cap)
    return out

# ======================
# 8) Ana fonksiyon
# ======================
def run_features(
    df: pd.DataFrame,
    *,
    topk_map: Optional[Dict[str, int]] = None,
    scale: str = "none",   # "none" | "standard" | "minmax"
    iqr_k: float = 1.5,
    ohe_min_count: Optional[int] = None,  # yeni: kategoriklerde rare-cap
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"run_features: 'df' pandas DataFrame olmalı, gelen: {type(df).__name__}")
    df = df.copy()

    ml_cols = ["KronikHastalik", "Alerji", "Tanilar", "UygulamaYerleri"]

    # --- sayısal
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X_num = df[num_cols].copy()
    if not X_num.empty:
        X_num = X_num.fillna(X_num.median(numeric_only=True))
        X_num = _iqr_winsorize(X_num, iqr_k=iqr_k)
        if scale == "standard":
            scaler = StandardScaler()
            X_num.loc[:, :] = scaler.fit_transform(X_num.values)
        elif scale == "minmax":
            mins = X_num.min()
            maxs = X_num.max()
            denom = (maxs - mins).replace(0, 1.0)
            X_num = (X_num - mins) / denom

    # --- kategorik
    cat_cols = [c for c in df.select_dtypes(include=["object", "category"]).columns if c not in ml_cols]
    X_cat = _one_hot_with_missing(df[cat_cols], min_count=ohe_min_count) if cat_cols else pd.DataFrame(index=df.index)

    # --- multi-label
    default_topk = {"KronikHastalik": 200, "Alerji": 200, "Tanilar": 200, "UygulamaYerleri": 200}
    if topk_map:
        default_topk.update({k: int(v) for k, v in topk_map.items()})

    diag_unknown = {
        "diğer", "diger", "tanımlanmamış", "tanimlanmamis",
        "şimdiki", "simdiki", "birden fazla yer", "birden fazla", "birdenfazla",
    }

    ml_parts = []
    for col in ml_cols:
        if col in df.columns:
            if col == "Tanilar":
                vocab = _build_topk_vocab(df[col], k=default_topk.get(col, 15), noise=None, canon=_canonicalize_diag)
                ml_parts.append(
                    _multilabel_binarize(
                        df[col], vocab=vocab, prefix=col,
                        noise=None, canon=_canonicalize_diag, unknown=diag_unknown
                    )
                )
            else:
                vocab = _build_topk_vocab(df[col], k=default_topk.get(col, 15), noise=None, canon=None)
                ml_parts.append(
                    _multilabel_binarize(df[col], vocab=vocab, prefix=col, noise=None, canon=None, unknown=None)
                )

    X_ml = pd.concat(ml_parts, axis=1) if ml_parts else pd.DataFrame(index=df.index)

    # --- birleştir
    parts = [p for p in [X_num, X_cat, X_ml] if not p.empty]
    out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
    out.reset_index(drop=True, inplace=True)

    bcols = out.select_dtypes(include=["bool"]).columns
    if len(bcols):
        out[bcols] = out[bcols].astype("uint8")

    return out
