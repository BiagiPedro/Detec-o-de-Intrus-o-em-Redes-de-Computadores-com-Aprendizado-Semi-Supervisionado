"""
Co-Training com Random Forest para Deteccao de Intrusao (CIC-IDS2017)
TCC - Pedro Biagi Dias
"""

import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

warnings.filterwarnings("ignore")


class _Tee:
    """Escreve simultaneamente em stdout e em um arquivo de log."""
    def __init__(self, arquivo):
        self._terminal = sys.stdout
        self._log = open(arquivo, "w", encoding="utf-8")

    def write(self, msg):
        self._terminal.write(msg)
        self._log.write(msg)

    def flush(self):
        self._terminal.flush()
        self._log.flush()

    def close(self):
        sys.stdout = self._terminal
        self._log.close()

# ==============================================================================
# STEP 0 - CONFIGURACOES
# ==============================================================================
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
DIR_RESULTADOS = Path(__file__).resolve().parent / "resultados-cotraining"

# Hiperparametros do Co-Training
N_ESTIMADORES  = 100   # arvores por Random Forest
N_CONFIANTES   = 100   # instancias mais confiantes selecionadas por iteracao
LIMIAR_CONF    = 0.90  # probabilidade minima para considerar rotulo confiante
N_ITERACOES    = 10    # iteracoes maximas do loop co-training
SEMENTE        = 42

# ==============================================================================
# STEP 1 - PREPARACAO DE PASTAS E ARQUIVO DE RELATORIO
# ==============================================================================
DIR_RESULTADOS.mkdir(exist_ok=True)

timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
arq_relatorio = DIR_RESULTADOS / f"resultados_cotraining_{timestamp}.csv"
arq_log       = DIR_RESULTADOS / f"log_cotraining_{timestamp}.txt"
sys.stdout    = _Tee(arq_log)

todos_resultados = []

inicio_geral = time.perf_counter()


# ==============================================================================
# FUNCOES AUXILIARES
# ==============================================================================

def dividir_views(n_features):
    """
    [Algoritmo 3, Linha 1] Divide as colunas em duas visoes disjuntas
    de forma deterministica:
      View 1 -> colunas 0     .. (n//2 - 1)   [primeira metade]
      View 2 -> colunas n//2  .. (n - 1)       [segunda metade]
    """
    metade = n_features // 2
    idx_v1 = np.arange(0, metade)
    idx_v2 = np.arange(metade, n_features)
    return idx_v1, idx_v2


def selecionar_confiantes(probabilidades, classes, n, limiar):
    """
    [Algoritmo 3, Linha 8] Seleciona as instancias mais confiantes.
    Retorna (indices, rotulos) das predicoes com probabilidade >= limiar,
    mantendo no maximo as 'n' de maior confianca.
    """
    conf_max = probabilidades.max(axis=1)
    rotulos  = classes[probabilidades.argmax(axis=1)]

    candidatos = np.where(conf_max >= limiar)[0]
    if len(candidatos) == 0:
        return ([], np.array([]))

    melhores = candidatos[np.argsort(conf_max[candidatos])[::-1][:n]]
    return (list(melhores), rotulos[melhores])


def co_training(X_L, y_L, X_U, idx_v1, idx_v2):
    """
    [Algoritmo 3] Loop Co-Training entre dois Random Forests em views
    disjuntas, com ENSINO CRUZADO e conjuntos de treino SEPARADOS.

    X_L, y_L : conjunto rotulado inicial (ponto de partida compartilhado)
    X_U      : conjunto nao rotulado (y desconhecido)
    idx_v1/v2: indices das colunas de cada visao
    """

    # -- Etapa A: Treinamento inicial [Linha 2] -------------------------------
    #   Cada RF parte do MESMO conjunto rotulado inicial, mas a partir daqui
    #   cada um tera o seu proprio conjunto (L1 e L2) crescendo separadamente.
    X_L1, y_L1 = X_L.copy(), y_L.copy()   # conjunto de treino exclusivo do RF1
    X_L2, y_L2 = X_L.copy(), y_L.copy()   # conjunto de treino exclusivo do RF2

    print(f"      [A] Treinamento inicial")
    print(f"          RF1 (View1: colunas {idx_v1[0]}-{idx_v1[-1]}) "
          f"treinando com {len(y_L1):,} amostras rotuladas... ", end="", flush=True)
    rf1 = RandomForestClassifier(n_estimators=N_ESTIMADORES, random_state=SEMENTE, n_jobs=-1)
    rf1.fit(X_L1[:, idx_v1], y_L1)
    print("OK")

    print(f"          RF2 (View2: colunas {idx_v2[0]}-{idx_v2[-1]}) "
          f"treinando com {len(y_L2):,} amostras rotuladas... ", end="", flush=True)
    rf2 = RandomForestClassifier(n_estimators=N_ESTIMADORES, random_state=SEMENTE, n_jobs=-1)
    rf2.fit(X_L2[:, idx_v2], y_L2)
    print("OK")

    print(f"          Nao rotulados disponiveis: {len(X_U):,}")

    X_U = X_U.copy()

    # -- Etapa B: Loop Co-Training [Linhas 3-12] ------------------------------
    print(f"\n      [B] Loop Co-Training (max {N_ITERACOES} iteracoes, "
          f"limiar={LIMIAR_CONF}, max_confiantes={N_CONFIANTES})")

    for it in range(N_ITERACOES):

        print(f"\n      --- Iteracao {it+1}/{N_ITERACOES} ---")

        # Criterio de parada: nao ha mais dados nao rotulados
        if len(X_U) == 0:
            print(f"          Conjunto nao rotulado vazio - encerrando loop.")
            break

        # B1 [Linhas 5-7]: cada RF preve X_U usando APENAS as colunas da sua visao
        print(f"          B1. RF1 e RF2 classificam {len(X_U):,} instancias nao rotuladas...")
        prob1 = rf1.predict_proba(X_U[:, idx_v1])
        prob2 = rf2.predict_proba(X_U[:, idx_v2])

        # B2 [Linha 8]: selecionar instancias com confianca acima do limiar
        sel1 = selecionar_confiantes(prob1, rf1.classes_, N_CONFIANTES, LIMIAR_CONF)
        sel2 = selecionar_confiantes(prob2, rf2.classes_, N_CONFIANTES, LIMIAR_CONF)

        idx_conf_rf1, rot_conf_rf1 = sel1   # instancias que o RF1 rotulou com confianca
        idx_conf_rf2, rot_conf_rf2 = sel2   # instancias que o RF2 rotulou com confianca

        n_sel1 = len(idx_conf_rf1)
        n_sel2 = len(idx_conf_rf2)
        print(f"          B2. RF1 selecionou {n_sel1} instancias confiantes "
              f"(serao passadas ao RF2)")
        print(f"              RF2 selecionou {n_sel2} instancias confiantes "
              f"(serao passadas ao RF1)")

        # Criterio de parada: nenhum rotulo confiante em nenhum dos RFs
        if n_sel1 == 0 and n_sel2 == 0:
            print(f"          Nenhum rotulo confiante encontrado - encerrando loop.")
            break

        # B3 [Linha 9]: ENSINO CRUZADO
        #   Confiantes do RF1  ->  conjunto de treino do RF2
        #   Confiantes do RF2  ->  conjunto de treino do RF1
        if n_sel1 > 0:
            X_L2 = np.vstack([X_L2, X_U[idx_conf_rf1]])
            y_L2 = np.concatenate([y_L2, rot_conf_rf1])

        if n_sel2 > 0:
            X_L1 = np.vstack([X_L1, X_U[idx_conf_rf2]])
            y_L1 = np.concatenate([y_L1, rot_conf_rf2])

        print(f"          B3. Ensino cruzado aplicado:")
        print(f"              Conjunto do RF1 (L1): {len(y_L1):,} amostras (+{n_sel2} vindas do RF2)")
        print(f"              Conjunto do RF2 (L2): {len(y_L2):,} amostras (+{n_sel1} vindas do RF1)")

        # B4 [Linhas 10-11]: re-treinar CADA RF com o SEU proprio conjunto expandido
        print(f"          B4. Re-treinando RF1 (com L1) e RF2 (com L2)... ",
              end="", flush=True)
        rf1.fit(X_L1[:, idx_v1], y_L1)
        rf2.fit(X_L2[:, idx_v2], y_L2)
        print("OK")

        # B5: remover de X_U todas as instancias ja incorporadas (por qualquer RF)
        usados = sorted(set(idx_conf_rf1) | set(idx_conf_rf2), reverse=True)
        X_U = np.delete(X_U, usados, axis=0)
        print(f"          B5. {len(usados)} instancias removidas de X_U "
              f"| Restantes nao rotuladas: {len(X_U):,}")

    return rf1, rf2


def prever(rf1, rf2, X, idx_v1, idx_v2):
    """
    Predicao final por MAXIMA CONFIANCA (julgamento paralelo das duas RFs).

    Para cada amostra de teste, RF1 (View1) e RF2 (View2) emitem sua predicao
    de forma independente. Em vez de fazer a media das probabilidades, escolhe-se
    a predicao do classificador que estiver MAIS CONFIANTE naquela amostra
    especifica (maior probabilidade da classe vencedora).

    A decisao e feita amostra a amostra: em algumas vence o RF1, em outras o RF2,
    aproveitando o fato de que cada classificador e especialista na sua visao
    de atributos.
    """
    prob1 = rf1.predict_proba(X[:, idx_v1])   # probabilidades do RF1 (View1)
    prob2 = rf2.predict_proba(X[:, idx_v2])   # probabilidades do RF2 (View2)

    conf1 = prob1.max(axis=1)                 # confianca do RF1 em cada amostra
    conf2 = prob2.max(axis=1)                 # confianca do RF2 em cada amostra

    pred1 = rf1.classes_[prob1.argmax(axis=1)]  # predicao do RF1
    pred2 = rf2.classes_[prob2.argmax(axis=1)]  # predicao do RF2

    # Onde RF1 esta mais (ou igualmente) confiante, usa pred1; caso contrario, pred2
    rf1_mais_confiante = conf1 >= conf2
    return np.where(rf1_mais_confiante, pred1, pred2)


# ==============================================================================
# STEP 2 - LOOP POR BASE (DIA)
# ==============================================================================
for base in BASES:
    nome = base["nome"]

    print(f"\n{'='*64}")
    print(f"  BASE: {nome}")
    print(f"{'='*64}")

    # -- STEP 2.1 - Carregar conjunto de teste fixo ---------------------------
    caminho_teste = DIR_AMOSTRAS / f"{nome}_holdout_teste.csv"
    df_teste      = pd.read_csv(caminho_teste, sep=";")
    label_col     = next(c for c in df_teste.columns if c.lower() == "label")

    X_test = df_teste.drop(columns=[label_col]).values
    y_test = df_teste[label_col].values

    n_features = X_test.shape[1]
    idx_v1, idx_v2 = dividir_views(n_features)

    n_ben = (y_test == 0).sum()
    n_atq = (y_test == 1).sum()
    print(f"  [2.1] Conjunto de teste carregado")
    print(f"        Amostras : {len(y_test):,}  "
          f"| Benigno: {n_ben:,}  | Ataque: {n_atq:,}")
    print(f"  [2.2] Divisao deterministica de features (sem embaralhamento)")
    print(f"        Total features : {n_features}")
    print(f"        View 1 (RF1)   : colunas {idx_v1[0]}-{idx_v1[-1]}  "
          f"({len(idx_v1)} features)")
    print(f"        View 2 (RF2)   : colunas {idx_v2[0]}-{idx_v2[-1]}  "
          f"({len(idx_v2)} features)\n")

    # -- STEP 2.3 - Loop por fracao de rotulagem ------------------------------
    for sufixo, label_frac in FRACOES:
        print(f"  {'-'*56}")
        print(f"  [2.3] Fracao rotulada: {label_frac}")

        # -- STEP 2.3.1 - Carregar fracao e separar rotulados / nao rotulados -
        caminho_frac = DIR_AMOSTRAS / f"{nome}_frac_{sufixo}.csv"
        df_frac      = pd.read_csv(caminho_frac, sep=";")

        y_frac = df_frac[label_col].values
        X_frac = df_frac.drop(columns=[label_col]).values

        # Instancias com y == -1 sao nao rotuladas (ocultas durante o treino)
        mask_rot     = y_frac != -1
        mask_nao_rot = np.logical_not(mask_rot)
        X_L          = X_frac[mask_rot]      # X rotulado (entrada conhecida)
        y_L          = y_frac[mask_rot]      # rotulos conhecidos
        X_U          = X_frac[mask_nao_rot]  # X nao rotulado (o algoritmo vai tentar rotular)

        rotulados = int(mask_rot.sum())
        n_ocultos = int(mask_nao_rot.sum())

        print(f"    [2.3.1] Separacao do conjunto de treino:")
        print(f"            X_L (rotulados)     : {rotulados:>8,} amostras - usadas no treino inicial")
        print(f"            X_U (nao rotulados) : {n_ocultos:>8,} amostras - o Co-Training ira rotular")
        print(f"            Total carregado     : {len(y_frac):>8,} amostras")

        # -- STEP 2.3.2 - Executar Co-Training ------------------------------
        print(f"\n    [2.3.2] Iniciando Co-Training:")
        t0 = time.perf_counter()
        rf1, rf2 = co_training(X_L, y_L, X_U, idx_v1, idx_v2)
        tempo_treino = time.perf_counter() - t0
        print(f"\n    [2.3.2] Co-Training concluido em {tempo_treino:.1f}s")

        # -- STEP 2.3.3 - Predicao no conjunto de teste (max confianca) ------
        #   Julgamento paralelo: em cada amostra vence o RF mais confiante
        print(f"    [2.3.3] Predicao no conjunto de teste (julgamento paralelo, max confianca)...")
        y_pred = prever(rf1, rf2, X_test, idx_v1, idx_v2)

        # -- STEP 2.3.4 - Metricas com Ataque (1) como classe Positiva -------
        print(f"    [2.3.4] Calculando metricas (Positivo = Ataque)...")
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec  = recall_score   (y_test, y_pred, pos_label=1, zero_division=0)
        f1   = f1_score       (y_test, y_pred, pos_label=1, zero_division=0)

        cm             = confusion_matrix(y_test, y_pred, labels=[0, 1])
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

        # Salva relatorio parcial apos cada fracao
        pd.DataFrame(todos_resultados).to_csv(arq_relatorio, index=False)

# ==============================================================================
# STEP 3 - RESUMO FINAL E RELATORIO
# ==============================================================================
tempo_total = time.perf_counter() - inicio_geral

df_rel = pd.DataFrame(todos_resultados)

print(f"\n{'='*64}")
print("  RESUMO GERAL")
print(f"{'='*64}")
print(df_rel.to_string(index=False))
print(f"\n  Tempo total : {tempo_total/60:.1f} min")
print(f"  Relatorio   : {arq_relatorio}")
print(f"  Log         : {arq_log}")

sys.stdout.close()