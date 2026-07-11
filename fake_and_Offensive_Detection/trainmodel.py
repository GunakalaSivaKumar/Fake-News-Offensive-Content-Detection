import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report


# Load dataset
df = pd.read_csv("english_fake_offensive_dataset_10000.csv")

# Features
X = df['text']
y_fake = df['news_label']
y_off = df['content_label']

# Vectorize
vectorizer = TfidfVectorizer(max_features=7000)
X_vec = vectorizer.fit_transform(X)

# ✅ CORRECT SPLIT
X_train, X_test, y_fake_train, y_fake_test, y_off_train, y_off_test = train_test_split(
    X_vec, y_fake, y_off, test_size=0.2, random_state=42
)

# Models
rf_fake = RandomForestClassifier(n_estimators=200, class_weight='balanced')
rf_off = RandomForestClassifier(n_estimators=200, class_weight='balanced')

# Train
rf_fake.fit(X_train, y_fake_train)
rf_off.fit(X_train, y_off_train)

# Predict
pred_fake = rf_fake.predict(X_test)
pred_off = rf_off.predict(X_test)

# Reports
print("\nFake Model:\n", classification_report(y_fake_test, pred_fake))
print("\nOffensive Model:\n", classification_report(y_off_test, pred_off))

# Save
pickle.dump(rf_fake, open("rf_fake_model.pkl", "wb"))
pickle.dump(rf_off, open("rf_offensive_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Models trained and saved!")