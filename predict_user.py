import pandas as pd
import joblib

# ==== LOAD MODEL ====
log_model = joblib.load("logistic_model.pkl")
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

# ==== INPUT USER ====
new_user_data = {}

print("Masukkan data pengguna:")
columns = [
    "Age",
    "Total_App_Usage_Hours",
    "Daily_Screen_Time_Hours",
    "Number_of_Apps_Used",
    "Social_Media_Usage_Hours",
    "Productivity_App_Usage_Hours",
    "Gaming_App_Usage_Hours"
]

for col in columns:
    value = float(input(f"{col}: "))
    new_user_data[col] = value

new_user_df = pd.DataFrame([new_user_data])

# ==== SCALING ====
new_user_scaled = scaler.transform(new_user_df)

# ==== PREDIKSI ====
kmeans_cluster = kmeans.predict(new_user_scaled)[0]
logistic_cluster = log_model.predict(new_user_scaled)[0]

# ==== LABEL ====
cluster_map = {
    0: "Casual / Social Media User 📱",
    1: "Gamer / Heavy User 🎮"
}

# ==== OUTPUT ====
print("\n=== HASIL ===")
print("KMeans:", cluster_map[kmeans_cluster])
print("Logistic:", cluster_map[logistic_cluster])