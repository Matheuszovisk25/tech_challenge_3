# previsoes.py — Endpoints para previsões baseadas em CSV (upload + consulta)
from __future__ import annotations
import io
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException, Query

router = APIRouter(prefix="/api/v1/previsoes", tags=["Previsões"])

# Onde o CSV fica salvo (ex.: ./data/previsoes.csv)
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = DATA_DIR / "previsoes.csv"

# ---------- Utils de normalização/conversão ----------

LONG_REQUIRED = ["data_or_ano", "y_or_yhat"]  # só para mensagem amigável

def _snake(s: str) -> str:
    import unicodedata, re
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.strip().lower().replace(" ", "_")
    s = s.replace("-", "_").replace(".", "_")
    s = re.sub(r"__+", "_", s)
    return s

def _read_csv_tolerant(raw: bytes) -> pd.DataFrame:
    # tenta padrão; se falhar, tenta ; e decimal=,
    try:
        return pd.read_csv(io.BytesIO(raw))
    except Exception:
        return pd.read_csv(io.BytesIO(raw), sep=";", decimal=",")

def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    # renomeia colunas p/ snake sem acento
    mapping = {c: _snake(str(c)) for c in df.columns}
    df = df.rename(columns=mapping)

    # alias comuns -> alvo
    alias = {
        "yhatlower": "yhat_lower",
        "yhatupper": "yhat_upper",
        "geradoem": "gerado_em",
        "serie": "serie_id",
        "serieid": "serie_id",
    }
    for a, b in alias.items():
        if a in df.columns and b not in df.columns:
            df = df.rename(columns={a: b})

    # garante colunas padrão (existem mesmo que vazias)
    for col in ["serie_id","produto","pais","data","ano","mes","y","yhat",
                "yhat_lower","yhat_upper","modelo","gerado_em"]:
        if col not in df.columns:
            df[col] = pd.NA

    # monta 'data' se precisar
    if df["data"].isna().all():
        if df["ano"].notna().any():
            ano = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")
            mes = pd.to_numeric(df["mes"], errors="coerce").astype("Int64").fillna(12)
            df["data"] = pd.to_datetime(
                {"year": ano, "month": mes, "day": 28},
                errors="coerce"
            )
    else:
        df["data"] = pd.to_datetime(df["data"], errors="coerce")

    # tipos numéricos principais
    for c in ["y","yhat","yhat_lower","yhat_upper"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # preenche serie_id, se faltar, com produto:pais
    if df["serie_id"].isna().all():
        df["serie_id"] = (df["produto"].fillna("?").astype(str) + ":" +
                          df["pais"].fillna("?").astype(str))

    # modelo/gerado_em default
    if df["modelo"].isna().all():
        df["modelo"] = "csv"
    if df["gerado_em"].isna().all():
        df["gerado_em"] = pd.Timestamp.utcnow()

    # ordena
    if "data" in df.columns:
        df = df.sort_values("data")

    return df

WIDE_COLS = [
    "producao_total","processamento_total","comercializacao_total",
    "importacao_qtd","importacao_valor","exportacao_qtd","exportacao_valor",
]

def _wide_to_long(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Converte tabela 'larga' (totais por ano) para o formato longo de previsões (somente histórico y)."""
    if "ano" not in df.columns:
        return None
    cols_present = [c for c in WIDE_COLS if c in df.columns]
    if not cols_present:
        return None

    # empilha
    long = df[["ano"] + cols_present].melt(id_vars="ano", var_name="serie", value_name="y")
    # data = 31/12 do ano
    long["data"] = pd.to_datetime(dict(year=long["ano"], month=12, day=31), errors="coerce")
    long["mes"] = 12

    # mapeia nome -> metadata simples
    def meta(serie: str):
        # ex.: "producao_total" -> ("Produção","BR")
        mapa = {
            "producao_total": ("Produção","BR"),
            "processamento_total": ("Processamento","BR"),
            "comercializacao_total": ("Comercialização","BR"),
            "importacao_qtd": ("Importação (qtd)","BR"),
            "importacao_valor": ("Importação (valor)","BR"),
            "exportacao_qtd": ("Exportação (qtd)","BR"),
            "exportacao_valor": ("Exportação (valor)","BR"),
        }
        return mapa.get(serie, (serie, "BR"))

    meta_df = long["serie"].apply(meta).apply(pd.Series)
    meta_df.columns = ["produto","pais"]
    long = pd.concat([long, meta_df], axis=1)

    # id estável
    long["serie_id"] = long["serie"].astype(str) + ":BR"
    # previsões ausentes (somente histórico)
    long["yhat"] = pd.NA
    long["yhat_lower"] = pd.NA
    long["yhat_upper"] = pd.NA
    long["modelo"] = "csv-wide"
    long["gerado_em"] = pd.Timestamp.utcnow()

    # ordena/seleciona
    cols = ["serie_id","produto","pais","data","ano","mes","y","yhat",
            "yhat_lower","yhat_upper","modelo","gerado_em"]
    return long[cols].sort_values(["serie_id","data"])

def _load_csv_current() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Nenhum CSV de previsões foi carregado ainda.")
    df = _read_csv_tolerant(CSV_PATH.read_bytes())
    df = df.rename(columns={c: _snake(str(c)) for c in df.columns})
    # tenta normalização "longa"
    df_long = _normalize_cols(df.copy())

    # Se não tem nem y nem yhat e tem colunas largas -> converte
    if df_long[["y","yhat"]].isna().all(axis=None):
        possible = _wide_to_long(df_long.copy())
        if possible is not None:
            df_long = possible

    # sanity mínima: precisa ter ao menos data/ano e alguma métrica (y ou yhat)
    if df_long["data"].isna().all() and df_long["ano"].isna().all():
        raise HTTPException(
            status_code=400,
            detail=f"CSV sem coluna de data/ano. Colunas obtidas: {', '.join(df.columns)}"
        )
    if df_long["y"].isna().all() and df_long["yhat"].isna().all():
        raise HTTPException(
            status_code=400,
            detail="CSV não possui 'y' nem 'yhat'. Para tabela larga, inclua colunas de totais por ano."
        )
    return df_long

# ---------- Endpoints ----------

@router.post("/upload")
async def upload_previsoes_csv(file: UploadFile = File(...)):
    """
    Envie seu CSV (o MESMO do drop files).
    A API salva em ./data/previsoes.csv e passa a servir /series e / (consulta).
    """
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Envie um arquivo .csv")

    raw = await file.read()
    # valida leitura antes de salvar
    try:
        df = _read_csv_tolerant(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Falha ao ler CSV: {e}")

    # salva
    CSV_PATH.write_bytes(raw)

    # tenta processar (para retornar um resumo ao cliente)
    try:
        df_long = _load_csv_current()
        # resumo de séries
        grp = (df_long.groupby(["serie_id","produto","pais"])
                      .agg(ini=("data","min"), fim=("data","max"), n=("data","count"))
                      .reset_index())
        summary = []
        for _, r in grp.iterrows():
            label = f"{(r['produto'] or '').strip()} · {(r['pais'] or '').strip()}  [{r['serie_id']}]"
            summary.append({
                "serie_id": r["serie_id"],
                "produto": r["produto"],
                "pais": r["pais"],
                "label": label,
                "inicio": str(r["ini"])[:10] if pd.notna(r["ini"]) else None,
                "fim":    str(r["fim"])[:10] if pd.notna(r["fim"]) else None,
                "obs": int(r["n"]),
            })
        return {
            "status": "ok",
            "linhas_lidas": int(len(df)),
            "linhas_processadas": int(len(df_long)),
            "series_detectadas": len(summary),
            "series": summary,
            "salvo_em": str(CSV_PATH),
        }
    except HTTPException as e:
        # se processamento falhar, ainda assim mantemos arquivo (para debug)
        raise e

@router.get("/series")
def listar_series():
    """
    Lista as séries disponíveis com label legível.
    """
    df = _load_csv_current()
    grp = (df.groupby(["serie_id","produto","pais"])
              .agg(ini=("data","min"), fim=("data","max"))
              .reset_index())
    out = []
    for _, r in grp.iterrows():
        label = f"{(r['produto'] or '').strip()} · {(r['pais'] or '').strip()}  [{r['serie_id']}]  ({str(r['ini'])[:10]} → {str(r['fim'])[:10]})"
        out.append({"serie_id": r["serie_id"], "produto": r["produto"], "pais": r["pais"], "label": label})
    return out

@router.get("/")
def consultar_previsoes(
    serie_id: Optional[str] = None,
    produto: Optional[str] = None,
    pais: Optional[str] = None,
    ano_min: Optional[int] = Query(default=None, ge=0),
    ano_max: Optional[int] = Query(default=None, ge=0),
    horizonte: str = Query(default="todos", pattern="^(todos|historico|previsao)$"),
    limit: int = Query(default=10000, ge=1, le=100000),
):
    """
    Retorna linhas da(s) série(s) filtradas.
    - horizonte: 'todos' | 'historico' (y não nulo) | 'previsao' (y nulo)
    """
    df = _load_csv_current()

    if serie_id:
        df = df[df["serie_id"] == serie_id]
    if produto:
        df = df[df["produto"] == produto]
    if pais:
        df = df[df["pais"] == pais]

    if ano_min is not None:
        anos = pd.to_datetime(df["data"]).dt.year
        df = df[anos >= int(ano_min)]
    if ano_max is not None:
        anos = pd.to_datetime(df["data"]).dt.year
        df = df[anos <= int(ano_max)]

    if horizonte == "historico":
        df = df[df["y"].notna()]
    elif horizonte == "previsao":
        df = df[df["y"].isna()]

    df = df.sort_values(["serie_id", "data"]).head(limit)

    # serialização leve
    def _to_py(v):
        if pd.isna(v):
            return None
        if isinstance(v, (pd.Timestamp, )):
            return v.isoformat()
        return v

    records = []
    cols = ["serie_id","produto","pais","data","ano","mes","y","yhat","yhat_lower","yhat_upper","modelo","gerado_em"]
    for _, r in df[cols].iterrows():
        records.append({c: _to_py(r[c]) for c in cols})

    return records
