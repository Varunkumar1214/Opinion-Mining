# Cloud Sentiment XAI Demo (Python + Flask)

This is an end-to-end sentiment analysis web application with a simple
"cloud-style" UI. It uses a Logistic Regression model with TF-IDF features
and provides a lightweight explainability view showing which tokens
contributed most to each prediction.

## Features

- End-to-end Python stack:
  - `train_model.py` to train a sentiment model on a small demo dataset
  - Flask web app for the UI (`app/main.py`)
- Cloud-style gradient UI (Tailwind CSS CDN)
- Real-time sentiment prediction (positive / negative)
- Confidence score
- Token-level contributions, approximated from model coefficients

## Project structure

```text
sentiment_app/
├─ app/
│  ├─ main.py          # Flask app entrypoint
│  ├─ model.py         # Loads model + provides predict & explain helpers
│  ├─ templates/
│  │  ├─ base.html     # Layout + Tailwind
│  │  └─ index.html    # Main page with form + results
│  └─ static/
│     └─ style.css     # (Optional) extra styles
├─ data/
│  └─ sentiment_dataset.csv   # Small demo dataset
├─ models/
│  └─ lr_tfidf_pipeline.joblib   # Created after training
├─ train_model.py      # Script to train and save the model
├─ requirements.txt    # Python dependencies
└─ README.md
```

## 1. Setup (local)

1. **Create and activate a virtual environment (recommended)**

   ```bash
   cd sentiment_app
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model**

   This trains a small Logistic Regression + TF-IDF pipeline on the demo CSV
   and saves it into `models/lr_tfidf_pipeline.joblib`.

   ```bash
   python train_model.py
   ```

   You should see logs including the accuracy on a small held-out test split.

4. **Run the web application**

   ```bash
   python -m app.main
   ```

   or

   ```bash
   python app/main.py
   ```

   By default Flask runs on `http://127.0.0.1:5000`.

5. **Open the UI**

   Visit `http://127.0.0.1:5000` in your browser.

   - Enter any short text, tweet, or review.
   - Click **"Run analysis"**.
   - The page will show:
     - Predicted sentiment (Positive / Negative)
     - Confidence percentage
     - Top contributing tokens with a simple bar visualisation

## 2. Notes & customisation

- The dataset in `data/sentiment_dataset.csv` is just a small demo.
  You can replace it with your own labelled dataset. Keep the column names
  `text` and `label` and re-run `python train_model.py`.
- The explanation is a lightweight, coefficient-based view:
  - The app looks at TF-IDF weights for each token in the input
  - Multiplies by the model coefficient for the predicted class
  - Uses the largest absolute values as "top contributing tokens"
- For a production application, you could extend this with:
  - Larger datasets (IMDB, Sentiment140, etc.)
  - Deep learning models (e.g., BiLSTM, BERT)
  - SHAP or LIME for more advanced explainability
  - Docker + cloud deployment (Render, Railway, AWS, etc.)

## 3. Troubleshooting

- **Model file not found**

  If you see an error like:

  > Model file not found at models/lr_tfidf_pipeline.joblib

  Make sure you have run:

  ```bash
  python train_model.py
  ```

  before starting the Flask app.

- **Port already in use**

  If something else is running on port 5000, either stop that process or
  edit `app/main.py` and change:

  ```python
  app.run(host="0.0.0.0", port=5000, debug=True)
  ```

  to use a different port, such as `5001`.
