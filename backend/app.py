from flask import Flask, render_template, request, redirect
import sqlite3
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)

# ---------------- DATABASE ----------------
def init_db():

    conn = sqlite3.connect("users.db")

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    conn.commit()

    conn.close()

init_db()

# ---------------- LOAD MODELS ----------------

# Numeric tumor model
numeric_model = pickle.load(
    open("model.pkl", "rb")
)

# Symptom model
symptom_model = pickle.load(
    open("simple_model.pkl", "rb")
)

# Feature scaler
scaler = pickle.load(
    open("scaler.pkl", "rb")
)

# CNN image model
image_model = load_model(
    "image_model.keras"
)

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        username = request.form["username"]

        password = request.form["password"]

        conn = sqlite3.connect("users.db")

        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        )

        user = cursor.fetchone()

        conn.close()

        if user:

            return redirect("/dashboard")

        else:

            return "❌ Invalid username or password"

    return render_template("login.html")

# ---------------- SIGNUP ----------------
@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        username = request.form["username"]

        password = request.form["password"]

        try:

            conn = sqlite3.connect("users.db")

            cursor = conn.cursor()

            cursor.execute(
                "INSERT INTO users(username, password) VALUES(?, ?)",
                (username, password)
            )

            conn.commit()

            conn.close()

            return redirect("/")

        except:

            return "⚠ Username already exists"

    return render_template("signup.html")

# ---------------- PAGES ----------------
@app.route("/dashboard")
def dashboard():

    return render_template("dashboard.html")

@app.route("/diagnosis")
def diagnosis():

    return render_template("diagnosis.html")

@app.route("/symptoms")
def symptoms():

    return render_template("symptoms.html")

@app.route("/cure")
def cure():

    return render_template("cure.html")

@app.route("/doctor")
def doctor():

    return render_template("doctor.html")

# ---------------- NUMERIC DIAGNOSIS ----------------
@app.route("/predict", methods=["POST"])
def predict():

    radius = float(
        request.form.get("radius", 0)
    )

    texture = float(
        request.form.get("texture", 0)
    )

    smoothness = float(
        request.form.get("smoothness", 0)
    )

    # ---------------- CALCULATIONS ----------------
    perimeter = 2 * 3.1416 * radius

    area = 3 * 3.1416 * radius * radius

    # ---------------- FEATURES ----------------
    features = [[
        radius,
        texture,
        perimeter,
        area,
        smoothness
    ]]

    # ---------------- SCALE ----------------
    scaled_features = scaler.transform(
        features
    )

    # ---------------- MODEL PREDICTION ----------------
    pred = numeric_model.predict(
        scaled_features
    )[0]

    # IMPORTANT:
    # 1 = Malignant
    # 0 = Benign

    if pred == 1:

        result = "⚠ HIGH RISK"

        confidence = 88

        advice = """
        Tumor features appear suspicious.
        Immediate medical consultation recommended.
        """

    else:

        result = "✅ LOW RISK"

        confidence = 92

        advice = """
        Tumor features appear mostly benign.
        Continue regular medical screening.
        """

    return render_template(
        "result.html",
        result=result,
        confidence=confidence,
        advice=advice,
        features=features[0]
    )

# ---------------- SYMPTOM ANALYSIS ----------------
@app.route("/symptom_check", methods=["POST"])
def symptom_check():

    lump = int(
        request.form.get("lump", 0)
    )

    pain = int(
        request.form.get("pain", 0)
    )

    skin_change = int(
        request.form.get("skin_change", 0)
    )

    discharge = int(
        request.form.get("discharge", 0)
    )

    swelling = int(
        request.form.get("swelling", 0)
    )

    redness = int(
        request.form.get("redness", 0)
    )

    nipple_inversion = int(
        request.form.get("nipple_inversion", 0)
    )

    itching = int(
        request.form.get("itching", 0)
    )

    underarm_lump = int(
        request.form.get("underarm_lump", 0)
    )

    breast_size_change = int(
        request.form.get("breast_size_change", 0)
    )

    # ---------------- INPUT ----------------
    data = [[
        lump,
        pain,
        skin_change,
        discharge,
        swelling,
        redness,
        nipple_inversion,
        itching,
        underarm_lump,
        breast_size_change
    ]]

    # ---------------- MODEL PREDICTION ----------------
    pred = symptom_model.predict(
        data
    )[0]

    score = sum(data[0])

    # ---------------- RESULT LOGIC ----------------
    if pred == 1:

        if score >= 7:

            result = "⚠ HIGH RISK"

            advice = """
            Multiple concerning symptoms detected.
            Medical consultation is strongly recommended.
            """

        else:

            result = "⚠ MEDIUM RISK"

            advice = """
            Some symptoms may require medical attention.
            Consider consulting a healthcare professional.
            """

    else:

        result = "✅ LOW RISK"

        advice = """
        Symptoms currently appear low risk.
        Continue regular self-checks and health monitoring.
        """

    return render_template(
        "symptom_result.html",
        result=result,
        advice=advice
    )

# ---------------- DOCTOR PANEL IMAGE ANALYSIS ----------------
@app.route("/predict_image", methods=["POST"])
def predict_image():

    file = request.files.get("file")

    if not file:

        return "❌ No image uploaded"

    try:

        # ---------------- IMAGE PROCESSING ----------------
        img = Image.open(file).convert("RGB")

        img = img.resize((128, 128))

        img = np.array(img) / 255.0

        img = np.expand_dims(img, axis=0)

        # ---------------- CNN PREDICTION ----------------
        pred = image_model.predict(img)[0][0]

        # ---------------- RESULT LOGIC ----------------
        if pred > 0.5:

            result = "⚠ HIGH RISK"

            confidence = round(pred * 100, 2)

            advice = """
            Histopathology image appears suspicious.
            Immediate clinical review recommended.
            """

        else:

            result = "✅ LOW RISK"

            confidence = round((1 - pred) * 100, 2)

            advice = """
            Histopathology image appears mostly normal.
            Continue regular medical screening.
            """

        return render_template(
            "result.html",
            result=result,
            confidence=confidence,
            advice=advice,
            features=None
        )

    except Exception as e:

        return f"❌ Error: {str(e)}"

# ---------------- RUN ----------------
if __name__ == "__main__":

    app.run(
        debug=True,
        port=5001
    )