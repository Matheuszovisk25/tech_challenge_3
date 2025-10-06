# api/v1/endpoints/previsoes_csv.py
# Lê EXATAMENTE o CSV e devolve as MESMAS colunas (não renomeia nem cria colunas novas).
# Não exige 'serie_id': se não existir, assume série única "S1".
# Rotas:
#   GET /api/v1/previsoes/series
#   GET /api/v1/previsoes

import os
from pathlib import Path
from typing import List, Optional, Literal, Dict, Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/previsoes", tags=["Previsões"])

def _resolve_csv_path() -> Path:
    env_path = os.getenv("CSV_PREVISOES_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"CSV_PREVISOES_PATH='{p}' não existe.")
        return p
    p = Path("data/previsoes.csv").resolve()
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail=f"CSV padrão não encontrado em '{p}'. "
                   f"Coloque o arquivo em data/previsoes.csv ou defina CSV_PREVISOES_PATH."
        )
    return p

_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "df": None}

def _load_df() -> pd.DataFrame:
    path = _resolve_csv_path()
    mtime = path.stat().st_mtime
    if _CACHE["df"] is not None and _CACHE["path"] == path and _CACHE["mtime"] == mtime:
        return _CACHE["df"]

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Falha ao ler CSV '{path}': {e}")

    # Regras mínimas: precisa ter 'data' (YYYY-MM-DD) OU 'ano'
    if "data" not in df.columns and "ano" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV precisa conter 'data' (YYYY-MM-DD) ou 'ano'.")

    # Colunas auxiliares internas (NÃO são devolvidas na resposta):
    if "data" in df.columns:
        df["_data_dt"] = pd.to_datetime(df["data"], errors="coerce")
        if df["_data_dt"].notna().any():
            df["_ano_aux"] = df["_data_dt"].dt.year
    elif "ano" in df.columns:
        df["_ano_aux"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")

    _CACHE.update({"path": path, "mtime": mtime, "df": df})
    return df

@router.get("/series")
def listar_series():
    """
    Lista as séries.
    - Se existir 'serie_id', usa os valores únicos do CSV.
    - Se NÃO existir, retorna uma série única 'S1'.
    O rótulo tenta usar 'produto'/'pais' se existirem (só para ficar amigável).
    """
    df = _load_df()

    if "serie_id" in df.columns and df["serie_id"].notna().any():
        series_ids = df["serie_id"].dropna().astype(str).unique().tolist()
        # metadata opcional para rótulo
        meta_prod = df.dropna(subset=["serie_id","produto"])["serie_id"].drop_duplicates() if "produto" in df.columns else pd.Series(dtype=object)
        meta_pais = df.dropna(subset=["serie_id","pais"])["serie_id"].drop_duplicates() if "pais" in df.columns else pd.Series(dtype=object)

        # range temporal
        if "_data_dt" in df.columns and df["_data_dt"].notna().any():
            ini = df.dropna(subset=["serie_id","_data_dt"]).groupby("serie_id")["_data_dt"].min()
            fim = df.dropna(subset=["serie_id","_data_dt"]).groupby("serie_id")["_data_dt"].max()
        else:
            ini = pd.Series(dtype="datetime64[ns]"); fim = pd.Series(dtype="datetime64[ns]")

        out = []
        for sid in series_ids:
            p = df.loc[df["serie_id"].astype(str)==sid, "produto"].dropna().astype(str).iloc[0] if "produto" in df.columns and (df["serie_id"].astype(str)==sid).any() and df.loc[df["serie_id"].astype(str)==sid,"produto"].dropna().any() else ""
            c = df.loc[df["serie_id"].astype(str)==sid, "pais"].dropna().astype(str).iloc[0] if "pais" in df.columns and (df["serie_id"].astype(str)==sid).any() and df.loc[df["serie_id"].astype(str)==sid,"pais"].dropna().any() else ""
            ini_s = ini.get(sid) if isinstance(ini, pd.Series) else None
            fim_s = fim.get(sid) if isinstance(fim, pd.Series) else None
            ini_txt = str(ini_s.date()) if pd.notna(ini_s) else "?"
            fim_txt = str(fim_s.date()) if pd.notna(fim_s) else "?"
            label = f"{p} · {c} [{sid}] ({ini_txt} → {fim_txt})".strip()
            out.append({"serie_id": sid, "produto": p or None, "pais": c or None, "label": label})
        return out

    # Sem 'serie_id' => série única
    p = (df["produto"].dropna().astype(str).iloc[0] if "produto" in df.columns and df["produto"].dropna().any() else "")
    c = (df["pais"].dropna().astype(str).iloc[0]    if "pais" in df.columns and df["pais"].dropna().any()    else "")
    if "_data_dt" in df.columns and df["_data_dt"].notna().any():
        ini_txt = str(df["_data_dt"].min().date()); fim_txt = str(df["_data_dt"].max().date())
    elif "_ano_aux" in df.columns and df["_ano_aux"].notna().any():
        ini_txt = str(int(df["_ano_aux"].min()));    fim_txt = str(int(df["_ano_aux"].max()))
    else:
        ini_txt = "?"; fim_txt = "?"
    label = f"{p} · {c} [S1] ({ini_txt} → {fim_txt})".strip()
    return [{"serie_id": "S1", "produto": p or None, "pais": c or None, "label": label}]

@router.get("/")
def listar_previsoes(
    serie_id: Optional[str] = Query(default=None),
    produto: Optional[str] = Query(default=None),
    pais: Optional[str] = Query(default=None),
    ano_min: Optional[int] = Query(default=None, ge=0),
    ano_max: Optional[int] = Query(default=None, ge=0),
    horizonte: Literal["todos","historico","previsao"] = Query(default="todos"),
    limit: int = Query(default=10000, ge=1, le=200000),
    offset: int = Query(default=0, ge=0),
):
    """
    Retorna as MESMAS colunas do CSV (sem renomear/criar), apenas:
      - ordena por data (se houver) ou por ano (se houver)
      - aplica filtros (produto/pais/ano; 'serie_id' é ignorado se não existir)
      - se houver coluna 'y', 'horizonte' filtra por y nulo/notnull
    """
    df = _load_df()

    # Filtros por 'serie_id' só se existir
    if serie_id is not None and "serie_id" in df.columns:
        df = df[df["serie_id"].astype(str) == str(serie_id)]

    if produto is not None and "produto" in df.columns:
        df = df[df["produto"].astype(str) == str(produto)]
    if pais is not None and "pais" in df.columns:
        df = df[df["pais"].astype(str) == str(pais)]

    if ano_min is not None and "_ano_aux" in df.columns:
        df = df[(df["_ano_aux"] >= int(ano_min))]
    if ano_max is not None and "_ano_aux" in df.columns:
        df = df[(df["_ano_aux"] <= int(ano_max))]

    # Horizonte só faz sentido se existir 'y'
    if "y" in df.columns:
        if horizonte == "historico":
            df = df[df["y"].notna()]
        elif horizonte == "previsao":
            df = df[df["y"].isna()]

    if df.empty:
        return []

    # Ordenação
    if "_data_dt" in df.columns and df["_data_dt"].notna().any():
        df = df.sort_values("_data_dt")
    elif "_ano_aux" in df.columns and df["_ano_aux"].notna().any():
        df = df.sort_values("_ano_aux")

    # Monta resposta preservando colunas originais (remove auxiliares)
    cols = list(df.columns)
    for aux in ["_data_dt", "_ano_aux"]:
        if aux in cols:
            cols.remove(aux)

    recs = df[cols].to_dict(orient="records")

    # Normaliza 'data' para YYYY-MM-DD apenas se existir e for parseável
    if "data" in cols:
        for r in recs:
            try:
                d = pd.to_datetime(r["data"], errors="coerce")
                r["data"] = None if pd.isna(d) else d.date().isoformat()
            except Exception:
                pass

    # Limit/offset
    return recs[offset: offset + limit]
