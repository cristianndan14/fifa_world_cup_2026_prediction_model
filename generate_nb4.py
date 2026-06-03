import json
import os
from pathlib import Path

nb = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Notebook 04 — Simulador de Monte Carlo (Validación Estocástica 2022)\n",
    "\n",
    "Objetivo: Comprobar si el modelo basado en Elo tenía la capacidad de prever las sorpresas de Qatar 2022 si reemplazamos la decisión determinista por un simulador estocástico (10.000 iteraciones)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "from pathlib import Path\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "try:\n",
    "    from google.colab import drive\n",
    "    drive.mount('/content/drive')\n",
    "    ROOT = Path('/content/drive/MyDrive/TSCDIA/MODELADO/Mundial2026_PrediccionTop2')\n",
    "except:\n",
    "    ROOT = Path('G:/Mi unidad/TSCDIA/MODELADO/Mundial2026_PrediccionTop2')\n",
    "\n",
    "PROCESSED = ROOT / 'data' / 'processed'\n",
    "df = pd.read_csv(PROCESSED / 'dataset_maestro_con_elo.csv')\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Preparación y Entrenamiento Base (1998-2018)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Recalcular features relativas\n",
    "grupo_stats = df.groupby(['mundial', 'grupo'])['elo_previo'].agg(['sum', 'count']).reset_index()\n",
    "grupo_stats.rename(columns={'sum': 'elo_grupo_total', 'count': 'equipos_en_grupo'}, inplace=True)\n",
    "df = df.merge(grupo_stats, on=['mundial', 'grupo'], how='left')\n",
    "df['elo_promedio_rivales_v2'] = (df['elo_grupo_total'] - df['elo_previo']) / (df['equipos_en_grupo'] - 1)\n",
    "df['diferencia_elo_vs_grupo_v2'] = df['elo_previo'] - df['elo_promedio_rivales_v2']\n",
    "df.drop(columns=['elo_grupo_total', 'equipos_en_grupo'], inplace=True)\n",
    "\n",
    "features = ['elo_previo', 'delta_elo_12m', 'diferencia_elo_vs_grupo_v2', 'ptos_eliminatorias_pp', 'mundiales_jugados_previos', 'participo_mundial_anterior']\n",
    "target = 'pasa_top2_grupo'\n",
    "\n",
    "df_train = df[df['mundial'] <= 2018].copy() # Entrenamos con todo hasta 2018\n",
    "df_2022  = df[df['mundial'] == 2022].copy()\n",
    "\n",
    "X_train, y_train = df_train[features].fillna(0), df_train[target]\n",
    "X_2022 = df_2022[features].fillna(0)\n",
    "\n",
    "rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42)\n",
    "rf.fit(X_train, y_train)\n",
    "\n",
    "df_2022['prob_rf'] = rf.predict_proba(X_2022)[:, 1]"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Simulador Estocástico (10,000 Iteraciones por Grupo)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "N_SIMULACIONES = 10000\n",
    "resultados_montecarlo = []\n",
    "\n",
    "for grupo, data in df_2022.groupby('grupo'):\n",
    "    equipos = data['equipo'].tolist()\n",
    "    probs = data['prob_rf'].values\n",
    "    \n",
    "    # Normalizamos las probabilidades para que sumen 1 (peso del bolillero)\n",
    "    pesos_sorteo = probs / probs.sum()\n",
    "    \n",
    "    # Diccionario para contar cuántas veces clasifica cada uno\n",
    "    conteos = {eq: 0 for eq in equipos}\n",
    "    \n",
    "    # Correr la simulación\n",
    "    # Fijamos semilla para reproducibilidad\n",
    "    np.random.seed(42 + ord(grupo))\n",
    "    for _ in range(N_SIMULACIONES):\n",
    "        # Elegimos 2 clasificados sin reposición\n",
    "        clasificados_sim = np.random.choice(equipos, size=2, replace=False, p=pesos_sorteo)\n",
    "        for eq in clasificados_sim:\n",
    "            conteos[eq] += 1\n",
    "            \n",
    "    # Guardar resultados\n",
    "    for eq in equipos:\n",
    "        row_data = data[data['equipo'] == eq].iloc[0]\n",
    "        resultados_montecarlo.append({\n",
    "            'grupo': grupo,\n",
    "            'equipo': eq,\n",
    "            'elo_previo': row_data['elo_previo'],\n",
    "            'clasifico_realidad': row_data['pasa_top2_grupo'],\n",
    "            'prob_rf_determinista': row_data['prob_rf'],\n",
    "            'prob_montecarlo': conteos[eq] / N_SIMULACIONES\n",
    "        })\n",
    "\n",
    "df_mc = pd.DataFrame(resultados_montecarlo)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Análisis de Resultados: ¿Vimos venir las sorpresas?"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "df_mc = df_mc.sort_values(by=['grupo', 'prob_montecarlo'], ascending=[True, False])\n",
    "\n",
    "print(\"=== SIMULACIÓN QATAR 2022 (10k Iteraciones) ===\\n\")\n",
    "for grupo, data in df_mc.groupby('grupo'):\n",
    "    print(f\"--- GRUPO {grupo} ---\")\n",
    "    for _, row in data.iterrows():\n",
    "        real_tag = '✅ PASÓ' if row['clasifico_realidad'] == 1 else '❌ AFUERA'\n",
    "        print(f\"{row['equipo']:<15} | Elo: {row['elo_previo']:.0f} | Modelo: {row['prob_rf_determinista']:.1%} -> Simulador MC: {row['prob_montecarlo']:.1%} [{real_tag}]\")\n",
    "    print(\"\\n\")\n"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open('G:/Mi unidad/TSCDIA/MODELADO/Mundial2026_PrediccionTop2/notebooks/04_simulacion_montecarlo_2022.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
