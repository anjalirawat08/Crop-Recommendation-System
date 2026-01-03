import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import tkinter as tk
from tkinter import messagebox, ttk

# Load dataset and prepare model
df = pd.read_excel("crop_recommendation.xlsx")

# Separate features and target
x = df.drop(columns=['crop_label'])
y = df['crop_label']

# Encode categorical features
le_dict = {}
for col in x.select_dtypes(include=['object']).columns:
    le_dict[col] = LabelEncoder()
    x[col] = le_dict[col].fit_transform(x[col])

# Encode target labels
le_crop = LabelEncoder()
y_encoded = le_crop.fit_transform(y)

# Feature selection using Random Forest
rf_fs = RandomForestClassifier(n_estimators=100, random_state=42)
rf_fs.fit(x, y_encoded)
feature_importances = pd.Series(rf_fs.feature_importances_, index=x.columns)
top_features = feature_importances.sort_values(ascending=False).head(8).index.tolist()

# Prepare scaled data
x_top = df[top_features].copy()
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_top)

# Train model on full dataset for prediction
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(x_scaled, y_encoded)

# ------------------ GUI ------------------
class CropPredictorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🌾 Crop Recommendation System")
        self.root.geometry("600x600")
        self.root.configure(bg="#f5f5f5")
        self.entries = {}

        # Title
        tk.Label(root, text="Crop Recommendation System", font=("Helvetica", 18, "bold"), bg="#f5f5f5").pack(pady=15)

        # Input frame
        input_frame = tk.Frame(root, bg="#ffffff", bd=2, relief=tk.RIDGE)
        input_frame.pack(pady=10, padx=20, fill="x")

        tk.Label(input_frame, text="Enter values for top features:", font=("Arial", 12, "bold"), bg="#ffffff").pack(pady=10)

        # Input fields 
        for idx, feature in enumerate(top_features):
            row_color = "#eaf2f8" if idx % 2 == 0 else "#ffffff"
            frame = tk.Frame(input_frame, bg=row_color, pady=5)
            frame.pack(fill="x")
            tk.Label(frame, text=feature + ":", width=20, anchor='w', bg=row_color, font=("Arial", 11)).pack(side=tk.LEFT, padx=5)
            entry = tk.Entry(frame, width=20, font=("Arial", 11))
            entry.pack(side=tk.LEFT, padx=5, pady=2)
            self.entries[feature] = entry

        # Predict button
        predict_btn = tk.Button(root, text="Predict Crop", command=self.predict_crop, bg="#4CAF50", fg="white",
                                font=("Arial", 12, "bold"), width=20, relief=tk.RAISED)
        predict_btn.pack(pady=20)

        # Result frame
        self.result_frame = tk.Frame(root, bg="#dff0d8", bd=2, relief=tk.RIDGE)
        self.result_frame.pack(pady=10, padx=20, fill="x")
        self.result_label = tk.Label(self.result_frame, text="", font=("Arial", 14, "bold"), bg="#dff0d8", fg="#155724")
        self.result_label.pack(pady=10)

    def predict_crop(self):
        try:
            input_values = []
            for feature in top_features:
                val = self.entries[feature].get()
                # Handle categorical features
                if feature in le_dict:
                    if val not in le_dict[feature].classes_:
                        messagebox.showerror("Error", f"Invalid category for {feature}. Choose from: {list(le_dict[feature].classes_)}")
                        return
                    val_encoded = le_dict[feature].transform([val])[0]
                    input_values.append(val_encoded)
                else:
                    input_values.append(float(val))
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numeric values for all features!")
            return

        # Scale input values
        input_scaled = scaler.transform([input_values])
        pred_encoded = rf_model.predict(input_scaled)[0]
        pred_crop = le_crop.inverse_transform([pred_encoded])[0]

        self.result_label.config(text=f"✅ Recommended Crop: {pred_crop}")

if __name__ == "__main__":
    root = tk.Tk()
    app = CropPredictorGUI(root)
    root.mainloop()
