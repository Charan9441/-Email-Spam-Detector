# Email Spam Detector

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56%2B-red.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0%2B-orange.svg)

An end-to-end Machine Learning project to classify emails and SMS messages as **Spam** or **Legitimate (Ham)**. This project includes full data preprocessing, exploratory data analysis, feature engineering, model training, and a beautifully unified interactive web application built with **Streamlit**.

## Features

- **Robust Text Preprocessing:** Automatically lowercases text, strips URLs, emails, phone numbers, and digits, removes English stopwords, and applies Porter Stemming.
- **Machine Learning Pipeline:** Trains multiple ML models (Multinomial Naive Bayes, Logistic Regression, Random Forest) on the UCI SMS Spam Collection dataset.
- **Model Persisting:** Serializes the optimal classification model (Logistic Regression paired with TF-IDF Vectorization) into a `.pkl` file for lightning-fast inference.
- **Beautiful Streamlit UI:** A unified frontend/backend interface to interactively paste emails and receive real-time classification with confidence percentages.
- **Visual Output:** Automatically generates visual exploratory analysis charts (Distribution, WordClouds, Confusion Matrices, ROC Curves) into an `outputs/` folder during training.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/email-spam-detector.git
   cd email-spam-detector
   ```

2. **Install dependencies:**
   Make sure you have Python 3.10+ installed. Then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Run the training pipeline:**
   To re-train the model from scratch, execute the Jupyter Notebook or run the setup script:
   ```bash
   jupyter notebook notebook.ipynb
   ```
   *This will let you re-run the cells to output the `.pkl` files and generate new analysis plots in the `outputs/` folder.*

## Running the App

To start the interactive Streamlit application:
```bash
streamlit run app.py
```

The app will instantly launch in your browser at `http://localhost:8501`.

## Project Structure

```text
email-spam-detector/
├── app.py                   # Streamlit web application
├── notebook.ipynb           # Step-by-step ML training pipeline 
├── spam.csv                 # Raw dataset
├── requirements.txt         # Project dependencies
├── spam_model.pkl           # Trained Logistic Regression model (Serialized)
├── tfidf_vectorizer.pkl     # TF-IDF Vectorizer (Serialized)
├── spam_pipeline.pkl        # Unified sklearn pipeline (Serialized)
└── outputs/                 # Auto-generated EDA and evaluation charts
```

## Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
