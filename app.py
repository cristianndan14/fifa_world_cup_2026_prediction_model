import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# Configuración de la página
st.set_page_config(page_title="Predicción Mundial 2026", page_icon="🏆", layout="wide")

# Logo
if os.path.exists('logo_mundial.jpg'):
    st.image('logo_mundial.jpg', width=150)

st.title("🏆 Simulador del Mundial 2026")
st.markdown("""
Esta aplicación predice qué equipos avanzarán a los Octavos de Final del Mundial 2026 utilizando un modelo de Machine Learning (Random Forest) validado históricamente.
Además, permite correr simulaciones de Monte Carlo para estimar la probabilidad de clasificación con mayor precisión agregando aletoriedad.
""")

@st.cache_resource
def load_model():
    return joblib.load("models/rf_model_2026.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("data/dataset_maestro_con_elo.csv")
    df_2026 = df[df['mundial'] == 2026].copy()
    return df_2026

try:
    if 'resultados_det' not in st.session_state:
        st.session_state.resultados_det = None
    if 'resultados_mc' not in st.session_state:
        st.session_state.resultados_mc = None
    if 'grupo_actual' not in st.session_state:
        st.session_state.grupo_actual = None

    model = load_model()
    df_2026 = load_data()
    
    features_modelo = [
        'elo_previo', 'delta_elo_12m', 'diferencia_elo_vs_grupo_v2',
        'ptos_eliminatorias_pp', 'mundiales_jugados_previos',
        'participo_mundial_anterior'
    ]
    
    if 'diferencia_elo_vs_grupo' in df_2026.columns and 'diferencia_elo_vs_grupo_v2' not in df_2026.columns:
        df_2026['diferencia_elo_vs_grupo_v2'] = df_2026['diferencia_elo_vs_grupo']

    grupos_unicos = sorted(df_2026['grupo'].dropna().unique())
    grupos_disponibles = ['Todos los grupos'] + grupos_unicos
    
    st.sidebar.header("Selecciona un Grupo")
    grupo_seleccionado = st.sidebar.selectbox("Grupo", grupos_disponibles)
    
    if st.session_state.grupo_actual != grupo_seleccionado:
        st.session_state.resultados_det = None
        st.session_state.resultados_mc = None
        st.session_state.grupo_actual = grupo_seleccionado
    
    if grupo_seleccionado == 'Todos los grupos':
        df_target = df_2026.copy()
        st.subheader("Todos los Grupos")
    else:
        df_target = df_2026[df_2026['grupo'] == grupo_seleccionado].copy()
        st.subheader(f"Grupo {grupo_seleccionado}")
        
    st.dataframe(df_target[['equipo', 'grupo', 'elo_previo', 'mundiales_jugados_previos', 'ptos_eliminatorias_pp']], use_container_width=True)

    col_btn1, col_btn2, col_btn3 = st.columns(3)

    # ==========================
    # PREDICCIÓN DETERMINÍSTICA
    # ==========================
    st.markdown("### 📊 Predicción Determinística")
    
    if col_btn1.button("Predecir Clasificados"):
        X = df_target[features_modelo]
        proba = model.predict_proba(X)
        df_res = df_target.copy()
        df_res['probabilidad_clasificar'] = proba[:, 1]
        
        df_res_ordenado = df_res.sort_values(by=['grupo', 'probabilidad_clasificar'], ascending=[True, False]).copy()
        df_res_ordenado['clasifica'] = False
        
        for g in df_res_ordenado['grupo'].unique():
            # los 2 primeros indices de cada grupo (mayor probabilidad)
            idxs = df_res_ordenado[df_res_ordenado['grupo'] == g].index[:2]
            df_res_ordenado.loc[idxs, 'clasifica'] = True
            
        st.session_state.resultados_det = df_res_ordenado
        
    if st.session_state.resultados_det is not None:
        resultados = st.session_state.resultados_det
        
        if grupo_seleccionado == 'Todos los grupos':
            st.success("Lista Consolidada de Clasificados (Top 2 por Grupo)")
            df_clasificados = resultados[resultados['clasifica'] == True]
            df_mostrar = df_clasificados[['equipo', 'grupo', 'probabilidad_clasificar']].reset_index(drop=True)
            df_mostrar = df_mostrar.sort_values(by='probabilidad_clasificar', ascending=False).reset_index(drop=True)
            st.dataframe(df_mostrar.style.format({"probabilidad_clasificar": "{:.1%}"}), use_container_width=True)
            
            st.markdown("#### Desglose por Grupos")
            cols = st.columns(4)
            for i, g in enumerate(grupos_unicos):
                g_df = resultados[resultados['grupo'] == g]
                with cols[i % 4]:
                    st.write(f"**Grupo {g}**")
                    for _, row in g_df.iterrows():
                        icono = "✅" if row['clasifica'] else "❌"
                        st.write(f"{icono} {row['equipo']} ({row['probabilidad_clasificar']:.0%})")
        else:
            col1, col2 = st.columns(2)
            clasif = resultados[resultados['clasifica'] == True]
            elim = resultados[resultados['clasifica'] == False]
            with col1:
                st.success("Equipos que avanzan (Top 2)")
                for _, row in clasif.iterrows():
                    st.write(f"**{row['equipo']}** ({row['probabilidad_clasificar']:.1%})")
            with col2:
                st.error("Equipos eliminados")
                for _, row in elim.iterrows():
                    st.write(f"{row['equipo']} ({row['probabilidad_clasificar']:.1%})")
            st.bar_chart(data=resultados.set_index('equipo')['probabilidad_clasificar'])
        
    st.markdown("---")
    
    # ==========================
    # SIMULACIÓN MONTE CARLO
    # ==========================
    st.markdown("### 🎲 Simulación de Monte Carlo")
    st.markdown("Corre múltiples simulaciones agregando ruido (aleatoriedad) al desempeño de los equipos para descubrir posibles 'batacazos' o sorpresas.")
    
    n_simulaciones = st.slider("Número de simulaciones", min_value=1000, max_value=5000, value=1000, step=1000)
    
    if col_btn2.button("Correr Simulaciones"):
        progress_bar = st.progress(0)
        clasificaciones = {equipo: 0 for equipo in df_target['equipo']}
        
        X_base = df_target[features_modelo].copy()
        
        for i in range(n_simulaciones):
            X_sim = X_base.copy()
            if 'elo_previo' in X_sim.columns:
                ruido = np.random.normal(0, 150, size=len(X_sim))
                X_sim['elo_previo'] += ruido
                
                if 'diferencia_elo_vs_grupo_v2' in X_sim.columns:
                    for g in df_target['grupo'].unique():
                        idx_grupo = df_target.index[df_target['grupo'] == g]
                        for idx in idx_grupo:
                            resto = X_sim.loc[idx_grupo.difference([idx]), 'elo_previo']
                            X_sim.loc[idx, 'diferencia_elo_vs_grupo_v2'] = X_sim.loc[idx, 'elo_previo'] - resto.mean()
            
            proba_sim = model.predict_proba(X_sim)[:, 1]
            df_temp = df_target.copy()
            df_temp['proba_sim'] = proba_sim
            
            for g in df_temp['grupo'].unique():
                g_df = df_temp[df_temp['grupo'] == g]
                top2 = g_df.nlargest(2, 'proba_sim')
                for eq in top2['equipo']:
                    clasificaciones[eq] += 1
                
            if i % max(1, n_simulaciones // 20) == 0:
                progress_bar.progress((i + 1) / n_simulaciones)
                
        progress_bar.progress(1.0)
        
        res_list = []
        for eq in clasificaciones:
            grupo_eq = df_target[df_target['equipo'] == eq]['grupo'].values[0]
            res_list.append({"Equipo": eq, "Grupo": grupo_eq, "Probabilidad Monte Carlo": clasificaciones[eq] / n_simulaciones})
        
        st.session_state.resultados_mc = pd.DataFrame(res_list).sort_values(by=["Grupo", "Probabilidad Monte Carlo"], ascending=[True, False])
        
    if col_btn3.button("Borrar Resultados"):
        st.session_state.resultados_det = None
        st.session_state.resultados_mc = None
        st.rerun()

    if st.session_state.resultados_mc is not None:
        st.write("### Resultados de la Simulación")
        resultados_mc = st.session_state.resultados_mc
        
        if grupo_seleccionado == 'Todos los grupos':
            st.success("Lista Consolidada (Top 2 más probables por Grupo tras Simulación)")
            clasif_mc = resultados_mc.groupby("Grupo").head(2).reset_index(drop=True)
            clasif_mc = clasif_mc.sort_values(by="Probabilidad Monte Carlo", ascending=False)
            st.dataframe(clasif_mc.style.format({"Probabilidad Monte Carlo": "{:.1%}"}), use_container_width=True)
            
            st.markdown("#### Desglose por Grupos")
            cols = st.columns(4)
            for i, g in enumerate(grupos_unicos):
                g_df = resultados_mc[resultados_mc['Grupo'] == g]
                with cols[i % 4]:
                    st.write(f"**Grupo {g}**")
                    for idx, row in g_df.iterrows():
                        is_top2 = row['Equipo'] in clasif_mc['Equipo'].values
                        icono = "✅" if is_top2 else "❌"
                        st.write(f"{icono} {row['Equipo']} ({row['Probabilidad Monte Carlo']:.0%})")
        else:
            st.dataframe(resultados_mc[['Equipo', 'Probabilidad Monte Carlo']].style.format({"Probabilidad Monte Carlo": "{:.1%}"}), use_container_width=True)
            st.bar_chart(data=resultados_mc.set_index('Equipo')['Probabilidad Monte Carlo'])

    # ==========================
    # COMPARACIÓN
    # ==========================
    if st.session_state.resultados_det is not None and st.session_state.resultados_mc is not None:
        st.markdown("---")
        st.markdown("### 🔍 Comparación: Determinístico vs. Monte Carlo")
        st.markdown("Analiza qué equipos se benefician o perjudican al introducir sorpresas (ruido estadístico) en el torneo.")
        
        df_det = st.session_state.resultados_det[['equipo', 'probabilidad_clasificar']].rename(columns={'equipo': 'Equipo', 'probabilidad_clasificar': 'Prob. Determinística'})
        df_mc = st.session_state.resultados_mc[['Equipo', 'Grupo', 'Probabilidad Monte Carlo']]
        
        df_comp = pd.merge(df_mc, df_det, on='Equipo', how='left')
        df_comp['Diferencia (MC - Det)'] = df_comp['Probabilidad Monte Carlo'] - df_comp['Prob. Determinística']
        
        df_comp_sorted = df_comp.sort_values(by='Diferencia (MC - Det)', ascending=False)
        
        st.dataframe(
            df_comp_sorted.style
            .format({
                "Probabilidad Monte Carlo": "{:.1%}",
                "Prob. Determinística": "{:.1%}",
                "Diferencia (MC - Det)": "{:+.1%}"
            }),
            use_container_width=True
        )

except Exception as e:
    st.error(f"Error al cargar el modelo o los datos: {e}")
