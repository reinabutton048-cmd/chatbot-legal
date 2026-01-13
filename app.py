import streamlit as st
import joblib
import pickle
import re
import numpy as np

st.title("⚖️ Clasificador Legal AI")
texto = st.text_area("Pega un texto legal:")

if st.button("Clasificar"):
    try:
        modelo = joblib.load('modelo_legal.pkl')
        with open('vectorizador.pkl', 'rb') as f:
            vectorizador = pickle.load(f)
        
        texto_limpio = re.sub(r'[^a-z0-9\sáéíóúñ]', ' ', texto.lower())
        texto_limpio = re.sub(r'\s+', ' ', texto_limpio).strip()
        
        if len(texto_limpio.split()) < 3:
            st.error("❌ Texto demasiado corto")
        else:
            X = vectorizador.transform([texto_limpio])
            pred = modelo.predict(X)[0]
            clase = "Caso Legal" if pred == 0 else "Estatuto Legal"
            st.success(f"✅ Resultado: {clase}")
    except Exception as e:
        st.error("⚠️ Error: Asegúrate de tener los archivos del modelo en esta carpeta.")