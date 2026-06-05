import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="IoT Vulnerability Detector", layout="centered")
st.title("🛡️ IoT Device Vulnerability Detector")
st.write("Aplikasi Pendeteksi Keamanan Perangkat IoT oleh Anggellia, Mourice, Wilsen.")

@st.cache_resource
def load_model():
    return joblib.load("pipeline_terbaik.pkl")

try:
    model_pipeline = load_model()
except FileNotFoundError:
    st.error("❌ File 'pipeline_terbaik.pkl' tidak ditemukan! Silakan upload model Anda ke Colab.")
    st.stop()

scaler = model_pipeline.named_steps['scaler']
try:
    # This line extracts all original feature names the scaler was fitted on
    semua_kolom_asli = scaler.feature_names_in_.tolist()
except AttributeError:
    st.error("❌ Model Anda sama sekali tidak menyimpan nama kolom asli. Silakan hubungi tim asisten.")
    st.stop()

# Get the feature selector from the pipeline to determine active features
selector = model_pipeline.named_steps['feature_selection']
masker_fitur = selector.get_support()
fitur_yang_aktif = pd.Series(semua_kolom_asli)[masker_fitur].tolist()

st.subheader("Masukkan Parameter Jaringan IoT :")

col1, col2 = st.columns(2)

# Create input fields only for the active features
# Initialize a dictionary to store input values
input_values = {}

with col1:
    # Example of how to add inputs for the active features.
    # You might need to adjust min_value, value based on feature characteristics.
    # For simplicity, default values are set to 0 or typical network values.
    if 'Source Host' in fitur_yang_aktif:
        input_values['Source Host'] = st.number_input("Source Host", min_value=0, value=0)
    if 'Destination Host' in fitur_yang_aktif:
        input_values['Destination Host'] = st.number_input("Destination Host", min_value=0, value=0)
    if 'Request URI Query' in fitur_yang_aktif:
        input_values['Request URI Query'] = st.number_input("Request URI Query", min_value=0, value=0)
    if 'Time to Live' in fitur_yang_aktif:
        input_values['Time to Live'] = st.number_input("Time to Live (TTL)", min_value=0, value=32)
    if 'Flags.1' in fitur_yang_aktif:
        input_values['Flags.1'] = st.number_input("Flags.1", min_value=0, value=0)

# Add placeholder inputs for features present in the original data but not active
# This ensures `data_user` has all expected columns for the scaler if needed.
for col in semua_kolom_asli:
    if col not in input_values:
        input_values[col] = 0 # Default to 0 for non-active or non-input features

if st.button("Cek Keamanan Perangkat"):
    # Create a DataFrame with all original columns, filled with default 0s
    data_user = pd.DataFrame(0, index=[0], columns=semua_kolom_asli)

    # Populate data_user with values from Streamlit inputs
    for feature_name, value in input_values.items():
        try:
            data_user[feature_name] = value
        except KeyError as ke:
            st.error(f"⚠️ Nama kolom {str(ke)} sedikit berbeda di model Anda. Tolong di cek ulang.")
            st.stop()

    try:
        prediksi = model_pipeline.predict(data_user)

        st.markdown("---")
        if prediksi[0] == 1:
            st.error("🚨 **Hasil Pengecekan : VULNERABLE (RAWAN)**\n\nPerangkat IoT terindikasi berada dalam serangan atau memiliki celah keamanan kritis!")
        else:
            st.success("🟢 **Hasil Pengecekan : SAFE (AMAN)**\n\nLalu lintas jaringan normal. Perangkat berada dalam kondisi aman.")

    except Exception as e:
        st.error("⚠️ Terjadi kendala saat melakukan kalkulasi model:")
        st.code(str(e))
