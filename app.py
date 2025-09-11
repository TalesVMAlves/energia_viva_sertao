import streamlit as st
import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import altair as alt

## Usinas que selecionamos para o MVP
USINAS_CONFIG = {
    "Conj. Oeste Seridó (UEE)": {
        "path": "datasets/preprocessados/oeste_serido_climatico_uee.csv",
        "tipo": "UEE",
        "modelo_path": "./artefatos/modelo_xgb_eolica.pkl"
    },
    "Conj. Simplice (UFV)": {
        "path": "datasets/preprocessados/conj_simplice_climatico_ufv.csv",
        "tipo": "UFV",
        "modelo_path": "./artefatos/modelo_xgb_solar.pkl" 
    }
}

@st.cache_data
def carregar_dados_e_modelo(caminho_modelo, caminho_dados):
    """Carrega o modelo e o dataset original, aplicando os mesmos passos de pré-processamento aplicados ao conjunto de treino."""
    try:
        model = joblib.load(caminho_modelo)
    except FileNotFoundError:
        st.error(f"Arquivo do modelo '{caminho_modelo}' não encontrado.")
        return None, None

    try:
        df_original = pd.read_csv(caminho_dados)
    except FileNotFoundError:
        st.error(f"Arquivo de dados '{caminho_dados}' não encontrado.")
        return None, None
    
    df_limpo = df_original.loc[:, df_original.nunique() > 1].copy()
    if "val_geraenergiaconmwmed" in df_limpo.columns:
        df_limpo = df_limpo.drop(columns=["val_geraenergiaconmwmed"])
    
    df_limpo["din_instante"] = pd.to_datetime(df_limpo["din_instante"])
    df_limpo["din_instante"] = df_limpo["din_instante"].dt.tz_localize(None)
    
    cols_to_drop = ["Hora", "Data", "Hora UTC", "Nome usina / conjunto com fonte", "dsc_estado", "id_local", 
                    "id_subsistema", "id_tpusina", "nom_pontoconexao", "nom_tipousinasite", 
                    "Tipo de Usina", "flg_usinaconjunto", "nom_usina"]
    
    df_limpo = df_limpo.drop(columns=[col for col in cols_to_drop if col in df_limpo.columns])
    
    df_limpo = df_limpo.sort_values(by="din_instante", ascending=True)

    colunas_renomeadas = ["data", "geracao_MW", "precipitacao_mm", "pressao_atm_mB", "pressao_atm_max_hora_mB", 
                          "pressao_atm_min_hora_mB", "radiacao_kg_m2", "temp_C", "temp_orvalho_C", 
                          "temp_max_hora_C", "temp_min_hora_C", "temp_orvalho_max_hora_C", 
                          "temp_orvalho_min_hora_C", "umidade_max_hora_pct", "umidade_min_hora_pct", 
                          "umidade_pct", "direcao_vento", "rajada_vento_max_hora", "velocidade_vento"]
    
    df_limpo.columns = colunas_renomeadas[:len(df_limpo.columns)]

    df_limpo = df_limpo.set_index("data")

    for col in df_limpo.columns:
        if df_limpo[col].dtype == 'object':
            df_limpo[col] = df_limpo[col].str.replace(',', '.').astype(float)
            
    return model, df_limpo


st.title('Previsão de Geração de Energia')

usina_selecionada = st.selectbox(
    "Selecione a Usina para a Previsão",
    options=list(USINAS_CONFIG.keys())
)

config = USINAS_CONFIG[usina_selecionada]
caminho_modelo = config["modelo_path"]
caminho_dados = config["path"]
tipo_usina_texto = "Eólica" if config["tipo"] == "UEE" else "Solar"

model, df_limpo = carregar_dados_e_modelo(caminho_modelo, caminho_dados)

if model is not None and df_limpo is not None:
    st.header(f'Usina Selecionada: {usina_selecionada}')
    st.write(f"Selecione uma data e hora para visualizar o histórico e a previsão para a geração de energia **{tipo_usina_texto}**.")

    min_date = df_limpo.index.min().date()
    max_date = df_limpo.index.max().date()

    selected_date = st.date_input("Selecione a data", value=datetime(2025, 7, 15), min_value=min_date, max_value=max_date)
    selected_time = st.time_input("Selecione a hora", value=datetime.strptime("12:00", "%H:%M").time(), step=3600)

    selected_datetime = datetime.combine(selected_date, selected_time)
    if st.button('Gerar Gráfico e Previsão'):
        last_known_datetime = selected_datetime - pd.Timedelta(hours=1)

        start_window = last_known_datetime - pd.Timedelta(days=3)
        end_window = last_known_datetime
        
        historical_data = df_limpo.loc[start_window:end_window, ['geracao_MW']].copy()
        historical_data['Tipo'] = 'Real'
        
        if historical_data.empty:
            st.warning("Não há dados históricos suficientes para a data selecionada. Por favor, escolha uma data posterior.")
        else:
            input_data = pd.DataFrame(index=[last_known_datetime])
            
            input_data["hora_sin"] = np.sin(2 * np.pi * selected_datetime.hour / 24)
            input_data["hora_cos"] = np.cos(2 * np.pi * selected_datetime.hour / 24)
            input_data["dia_semana_sin"] = np.sin(2 * np.pi * selected_datetime.weekday() / 7)
            input_data["dia_semana_cos"] = np.cos(2 * np.pi * selected_datetime.weekday() / 7)
            input_data["mes_sin"] = np.sin(2 * np.pi * selected_datetime.month / 31)
            input_data["mes_cos"] = np.cos(2 * np.pi * selected_datetime.month / 31)

            lags_necessarios = [1, 2, 3, 24, 25, 26]
            for lag in lags_necessarios:
                lag_datetime = last_known_datetime - pd.Timedelta(hours=lag)
                if lag_datetime in df_limpo.index:
                    input_data[f'geracao_MW_lag_{lag}'] = df_limpo.loc[lag_datetime, 'geracao_MW']
                else:
                    input_data[f'geracao_MW_lag_{lag}'] = df_limpo['geracao_MW'].mean()

            weather_columns = [col for col in df_limpo.columns if 'geracao' not in col and '_sin' not in col and '_cos' not in col]
            for col in weather_columns:
                if last_known_datetime in df_limpo.index:
                    input_data[col] = df_limpo.loc[last_known_datetime, col]
                else:
                    input_data[col] = df_limpo[col].mean()

            try:
                model_columns = model.get_booster().feature_names
                input_df_reordered = input_data[model_columns]
                prediction = model.predict(input_df_reordered)
                prediction_value = prediction[0]

                prediction_datetime = selected_datetime
                
                prediction_df = pd.DataFrame({'geracao_MW': [prediction_value], 'Tipo': ['Previsão']}, index=[prediction_datetime])
                plot_df = pd.concat([historical_data, prediction_df]).reset_index().rename(columns={'index': 'data'})

                st.subheader(f'Previsão para {selected_datetime.strftime("%d/%m/%Y %H:%M")}')
                st.write(f"Exibindo histórico de geração real até {last_known_datetime.strftime('%d/%m/%Y %H:%M')}.")
                
                st.metric(
                    label=f"Previsão para a hora selecionada ({prediction_datetime.strftime('%H:%M')})",
                    value=f"{prediction_value:.2f} MW"
                )

                axis_max_time = prediction_datetime + pd.Timedelta(hours=6) ## Aumenta o max value do x-axis para melhorar a visualização.
                x_axis = alt.X('data:T', title='Data e Hora', scale=alt.Scale(domain=[start_window, axis_max_time]))

                line = alt.Chart(plot_df.query("Tipo == 'Real'")).mark_line().encode(
                    x=x_axis, y=alt.Y('geracao_MW:Q', title='Geração (MW)'), tooltip=['data:T', 'geracao_MW:Q']
                )
                point = alt.Chart(plot_df.query("Tipo == 'Previsão'")).mark_point(
                    size=100, color='red', filled=True
                ).encode(
                    x=x_axis, y=alt.Y('geracao_MW:Q'), tooltip=['data:T', 'geracao_MW:Q']
                )
                
                final_chart = (line + point).properties(
                    title=f"Geração de Energia {tipo_usina_texto}"
                ).interactive()

                st.altair_chart(final_chart, use_container_width=True)

            except Exception as e:
                st.error(f"Ocorreu um erro durante a previsão: {e}")