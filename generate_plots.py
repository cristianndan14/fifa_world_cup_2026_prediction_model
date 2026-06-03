import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from pathlib import Path

ROOT = Path('G:/Mi unidad/TSCDIA/MODELADO/Mundial2026_PrediccionTop2')
PROCESSED = ROOT / 'data' / 'processed'
REPORTS = ROOT / 'reports'
REPORTS.mkdir(exist_ok=True)

df = pd.read_csv(PROCESSED / 'dataset_maestro_con_elo.csv')

grupo_stats = df.groupby(['mundial', 'grupo'])['elo_previo'].agg(['sum', 'count']).reset_index()
grupo_stats.rename(columns={'sum': 'elo_grupo_total', 'count': 'equipos_en_grupo'}, inplace=True)
df = df.merge(grupo_stats, on=['mundial', 'grupo'], how='left')
df['elo_promedio_rivales_v2'] = (df['elo_grupo_total'] - df['elo_previo']) / (df['equipos_en_grupo'] - 1)
df['diferencia_elo_vs_grupo_v2'] = df['elo_previo'] - df['elo_promedio_rivales_v2']

features = ['elo_previo', 'delta_elo_12m', 'diferencia_elo_vs_grupo_v2', 'ptos_eliminatorias_pp', 'mundiales_jugados_previos', 'participo_mundial_anterior']
target = 'pasa_top2_grupo'

df_train = df[df['mundial'] <= 2022]
X = df_train[features].fillna(0)
y = df_train[target]

rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42)
rf.fit(X, y)

# 1. Feature Importance
plt.figure(figsize=(10, 6))
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True)
importances.plot(kind='barh', color='skyblue')
plt.title('Importancia de las Variables (Feature Importance)')
plt.xlabel('Importancia Relativa')
plt.tight_layout()
plt.savefig(REPORTS / 'feature_importance.png')
plt.close()

# 2. Plot one Tree (max depth 3 for visibility)
rf_viz = RandomForestClassifier(n_estimators=1, max_depth=3, random_state=42)
rf_viz.fit(X, y)
plt.figure(figsize=(20, 10))
plot_tree(rf_viz.estimators_[0], feature_names=features, class_names=['Afuera', 'Clasifica'], filled=True, rounded=True, proportion=True)
plt.title('Árbol de Decisión Simplificado (Profundidad 3)')
plt.savefig(REPORTS / 'tree_plot.png')
plt.close()
