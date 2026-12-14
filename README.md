# Titanic Survival Predictor - Project 05

Interactive Streamlit app using the Decision Tree model saved in Project 04.

## Files

- `app.py` - Streamlit application
- `model.joblib` - trained Project 04 Decision Tree model
- `requirements.txt` - Python dependencies

## Run locally

1. Install Python.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy

Push all three files to a GitHub repository. On Streamlit Community Cloud,
create an app using the repository and select `app.py` as the main file.

## Model compatibility

The supplied model was serialized with scikit-learn 1.6.1, so
`requirements.txt` pins that version to reduce model-loading compatibility
problems. Keep the feature order as `pclass`, `sex`, `age`, `fare`.
Gender encoding from Project 04: Female = 1, Male = 0.

This is an educational prediction using historical Titanic data. It is not
a guarantee of an actual outcome.
"# Titanic-ML-App" 
