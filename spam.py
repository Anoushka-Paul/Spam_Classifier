import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)   
    return text

df['message'] = df['message'].apply(clean_text)

df['label'] = df['label'].map({'ham': 0, 'spam': 1})
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1,2),   
    max_df=0.9,
    min_df=2
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

msgs = [
    "Win money now!!! Limited time offer", #spam
    "URGENT! You have won a 1 week FREE membership. Call now!", #spam
    "Hey, are we still meeting for lunch today?", #safe
    "Congratulations! Claim your free prize by clicking this link", #spam
    "Can you send me the notes from yesterday’s class?", #safe
    "You have been selected for a cash reward of ₹50,000", #spam
    "Reminder: Your appointment is scheduled for tomorrow", #safe
    "Get free entry into our contest, text WIN to 12345", #spam
    "Bro where are you? I’ve been waiting for 10 minutes", #safe
    "Exclusive deal just for you, buy now and save big" #spam
]

for m in msgs:
    vec = vectorizer.transform([m])
    res = model.predict(vec)[0]
    print(m, "->", "Spam" if res == 1 else "Not Spam")