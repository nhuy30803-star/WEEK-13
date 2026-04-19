import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import nltk
from nltk.corpus import stopwords
import string

# Download stopwords
nltk.download('stopwords')

def preprocess_text(text):
    # Remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])
    # Convert to lowercase
    text = text.lower()
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

def main():
    # 1. Load the dataset
    # The dataset is tab-separated and has no header
    df = pd.read_csv('sms.tsv', sep='\t', names=['label', 'message'])
    print("Dataset Head:")
    print(df.head())
    
    # 2. Exploratory Data Analysis
    print("\nClass Distribution:")
    print(df['label'].value_counts())
    
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df)
    plt.title('Distribution of Spam and Ham')
    plt.savefig('distribution.png')
    
    # 3. Preprocessing
    print("\nPreprocessing text...")
    df['clean_message'] = df['message'].apply(preprocess_text)
    
    # 4. Feature Extraction
    cv = CountVectorizer()
    X = cv.fit_transform(df['clean_message'])
    y = df['label']
    
    # 5. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. Model Training
    print("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # 7. Model Evaluation
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    
    print("\nProject completed successfully. Outputs saved: distribution.png, confusion_matrix.png")

if __name__ == "__main__":
    main()
