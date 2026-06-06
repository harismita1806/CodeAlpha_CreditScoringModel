from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    income = float(request.form["income"])
    bank = float(request.form["bank"])
    card = float(request.form["card"])
    interest = float(request.form["interest"])
    loan = float(request.form["loan"])

    # Prepare input for prediction
    data = [[age, income, bank, card, interest, loan]]

    prediction = model.predict(data)[0]

    # Display result
    if prediction == 0:
        result = "🟢 GOOD CREDIT SCORE"

    elif prediction == 1:
        result = "🔴 POOR CREDIT SCORE"

    else:
        result = "🟡 STANDARD CREDIT SCORE"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)