import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


df=pd.read_csv(r"D:\MyProjcet\aitext\AI Generated Essays Dataset.csv")
df.head()  # Display the first few rows of the DataFrame
# Data Preprocessing
X = df['text']
y = df['generated']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorization
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)

# Train the model
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

# Streamlit Application
st.title("Text Classification App")
st.write("Input a text description to classify it into categories.")

# Input text box for user
user_input = st.text_area("Enter Text Here:")

if st.button("Classify"):
    if user_input:
        # Vectorize the user input
        user_input_vectorized = vectorizer.transform([user_input])
        
        # Make prediction
        prediction = model.predict(user_input_vectorized)
        
        # Display the prediction result
        st.success(f'The predicted category is: **{prediction[0]}**')
    else:
        st.warning("Please enter some text to classify.")