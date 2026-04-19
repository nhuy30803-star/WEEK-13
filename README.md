# Week 13: SMS Spam Detection Project

## Project Overview
This project focuses on detecting spam messages in SMS data using Machine Learning techniques. It is part of the "Detection" project series.

## Features
- **Data Loading:** Loads the SMS Spam Collection dataset.
- **Preprocessing:** Cleans text by removing punctuation, converting to lowercase, and removing stop words.
- **Vectorization:** Converts text data into numerical features using `CountVectorizer`.
- **Classification:** Uses a Multinomial Naive Bayes classifier to distinguish between 'ham' (legitimate) and 'spam' messages.
- **Evaluation:** Provides accuracy metrics, a classification report, and a confusion matrix visualization.

## Performance
- **Accuracy:** ~97.5%
- **Outputs:**
  - `distribution.png`: Visualization of class distribution.
  - `confusion_matrix.png`: Model performance breakdown.

## Installation & Usage
1. Ensure you have the dependencies installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the detection script:
   ```bash
   python spam_detection.py
   ```

## Dependencies
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- nltk
