from flask import Flask, render_template, request
from app.model import SentimentModel

app = Flask(__name__)
model = SentimentModel()

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    text = ""
    error = None
    if request.method == "POST":
        text = request.form.get("text", "").strip()
        if not text:
            error = "Please enter some text to analyse."
        else:
            try:
                label, confidence, _ = model.predict(text)
                _, top_tokens = model.explain(text, top_k=10)
                result = {
                    "label": label,
                    "confidence": confidence,
                    "tokens": top_tokens,
                }
            except Exception as exc:
                error = f"Error during prediction: {exc}"

    return render_template("index.html", result=result, text=text, error=error)

if __name__ == "__main__":
    # Run in debug mode for local development
    app.run(host="0.0.0.0", port=5000, debug=True)
