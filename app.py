from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("heart_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        age = int(request.form["age"])
        sex = int(request.form["sex"])
        cp = int(request.form["cp"])
        trestbps = int(request.form["trestbps"])
        chol = int(request.form["chol"])
        fbs = int(request.form["fbs"])
        restecg = int(request.form["restecg"])
        thalach = int(request.form["thalach"])
        exang = int(request.form["exang"])
        oldpeak = float(request.form["oldpeak"])
        slope = int(request.form["slope"])
        ca = int(request.form["ca"])
        thal = int(request.form["thal"])

        # Buat dataframe
        features = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg,
                                  thalach, exang, oldpeak, slope, ca, thal]],
                                columns=["age","sex","cp","trestbps","chol","fbs",
                                         "restecg","thalach","exang","oldpeak","slope","ca","thal"])

        # Prediksi
        prediction = model.predict(features)[0]
        hasil = "⚠️ Penyakit Jantung" if prediction == 1 else "✅ Sehat"

        return render_template("index.html", prediction_text=f"Hasil Prediksi: {hasil}")

if __name__ == "__main__":
    app.run(debug=True)
