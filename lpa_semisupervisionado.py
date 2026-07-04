"""
Label Propagation para Deteccao de Intrusao (CIC-IDS2017)
TCC - Pedro Biagi Dias
"""

import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.semi_supervised import LabelPropagation
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 0 — CONFIGURACOES
# ══════════════════════════════════════════════════════════════════════════════
#
#   Somente Tuesday:  BASES = [{"nome": "Tuesday"}]
#   Somente Friday:   BASES = [{"nome": "Friday"}]
#
BASES = [
    {"nome": "Tuesday"},  # SMOTE ja nas fracoes geradas por gerar_amostragens.py
    {"nome": "Friday"},   # sem SMOTE
]

FRACOES = [("01", "1%"), ("05", "5%"), ("10", "10%"), ("50", "50%")]

DIR_AMOSTRAS   = Path(__file__).resolve().parent / "amostragem-fracionada"
DIR_RESULTADOS = Path(__file__).resolve().parent / "resultados-lpa"

# Hiperparametros do LPA
# n_neighbors: vizinhos no grafo KNN — valor menor = mais rapido, menor propagacao
# max_iter   : limite de iteracoes — 100 e suficiente para convergencia pratica
# tol        : tolerancia de convergencia
N_VIZINHOS = 7
MAX_ITER   = 100
TOL        = 1e-3

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — PREPARACAO DE PASTAS E ARQUIVO DE RELATORIO
# ══════════════════════════════════════════════════════════════════════════════
DIR_RESULTADOS.mkdir(exist_ok=True)

timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
arq_relatorio = DIR_RESULTADOS / f"resultados_lpa_{timestamp}.csv"

todos_resultados = []

inicio_geral = time.perf_counter()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — LOOP POR BASE (DIA)
# ══════════════════════════════════════════════════════════════════════════════
for base in BASES:
    nome = base["nome"]

    print(f"\n{'═'*64}")
    print(f"  BASE: {nome}")
    print(f"{'═'*64}")

    # ── STEP 2.1 — Carregar conjunto de teste fixo ────────────────────────────
    caminho_teste = DIR_AMOSTRAS / f"{nome}_holdout_teste.csv"
    df_teste      = pd.read_csv(caminho_teste, sep=";")
    label_col     = next(c for c in df_teste.columns if c.lower() == "label")

    X_test = df_teste.drop(columns=[label_col]).values
    y_test = df_teste[label_col].values

    n_ben = (y_test == 0).sum()
    n_atq = (y_test == 1).sum()
    print(f"  Teste: {len(y_test):,} amostras  "
          f"| Benigno: {n_ben:,}  | Ataque: {n_atq:,}\n")

    # ── STEP 2.2 — Loop por fracao de rotulagem ───────────────────────────────
    for sufixo, label_frac in FRACOES:
        print(f"  {'─'*56}")
        print(f"  Fracao rotulada: {label_frac}")

        # ── STEP 2.2.1 — Carregar fracao de treino ────────────────────────────
        #   Tuesday: SMOTE ja aplicado nos rotulados durante gerar_amostragens.py
        #   Friday : fracao bruta sem SMOTE
        caminho_frac = DIR_AMOSTRAS / f"{nome}_frac_{sufixo}.csv"
        df_frac      = pd.read_csv(caminho_frac, sep=";")

        y_frac = df_frac[label_col].values
        X_frac = df_frac.drop(columns=[label_col]).values

        mask_rot  = y_frac != -1
        rotulados = int(mask_rot.sum())
        n_ocultos = int((~mask_rot).sum())

        print(f"    Rotulados : {rotulados:>8,}")
        print(f"    Ocultos   : {n_ocultos:>8,}")
        print(f"    Total fit : {len(y_frac):>8,}")

        # ── STEP 2.2.2 — Treinar LPA ──────────────────────────────────────────
        #   kernel='knn' com n_jobs=-1 e o modo mais rapido no sklearn para
        #   datasets grandes; max_iter=100 limita o tempo sem sacrificar qualidade.
        lpa = LabelPropagation(
            kernel="knn",
            n_neighbors=N_VIZINHOS,
            max_iter=MAX_ITER,
            tol=TOL,
            n_jobs=-1,
        )

        print(f"    Treinando LPA... ", end="", flush=True)
        t0           = time.perf_counter()
        lpa.fit(X_frac, y_frac)
        tempo_treino = time.perf_counter() - t0
        print(f"concluido em {tempo_treino:.1f}s")

        # ── STEP 2.2.3 — Predicao no conjunto de teste ────────────────────────
        y_pred = lpa.predict(X_test)

        # ── STEP 2.2.4 — Metricas com Ataque (1) como classe Positiva ─────────
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec  = recall_score   (y_test, y_pred, pos_label=1, zero_division=0)
        f1   = f1_score       (y_test, y_pred, pos_label=1, zero_division=0)

        # labels=[0,1] garante ordem: TN FP / FN TP
        cm          = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        print()
        print(classification_report(
            y_test, y_pred,
            target_names=["Benigno (0)", "Ataque  (1)"],
            digits=4,
        ))
        print(f"    Matriz de Confusao (Positivo = Ataque):")
        print(f"      TP={tp:,}  FP={fp:,}  FN={fn:,}  TN={tn:,}")
        print(f"    Acuracia  : {acc :.4f}")
        print(f"    Precisao  : {prec:.4f}  (Ataque)")
        print(f"    Recall    : {rec :.4f}  (Ataque)")
        print(f"    F1-Score  : {f1  :.4f}  (Ataque)")
        print()

        todos_resultados.append({
            "dia"             : nome,
            "fracao_rotulada" : label_frac,
            "rotulados"       : rotulados,
            "nao_rotulados"   : n_ocultos,
            "acuracia"        : round(acc,  4),
            "precisao_ataque" : round(prec, 4),
            "recall_ataque"   : round(rec,  4),
            "f1_ataque"       : round(f1,   4),
            "TP"              : int(tp),
            "FP"              : int(fp),
            "FN"              : int(fn),
            "TN"              : int(tn),
            "tempo_treino_s"  : round(tempo_treino, 1),
        })

        # Salva relatorio parcial apos cada fracao — util se o processo for
        # interrompido antes de completar todas as combinacoes.
        pd.DataFrame(todos_resultados).to_csv(arq_relatorio, index=False)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — RESUMO FINAL E RELATORIO
# ══════════════════════════════════════════════════════════════════════════════
tempo_total = time.perf_counter() - inicio_geral

df_rel = pd.DataFrame(todos_resultados)

print(f"\n{'═'*64}")
print("  RESUMO GERAL")
print(f"{'═'*64}")
print(df_rel.to_string(index=False))
print(f"\n  Tempo total : {tempo_total/60:.1f} min")
print(f"  Relatorio   : {arq_relatorio}")
