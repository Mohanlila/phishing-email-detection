import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# Load dataset
data = pd.read_csv("emails.csv")


# Combine subject and body
data["subject"] = data["subject"].fillna("")
data["body"] = data["body"].fillna("")

data["text"] = (
    data["subject"] +
    " " +
    data["body"]
)


# URL feature
def count_urls(text):

    return len(
        re.findall(
            r"https?://|www\.",
            str(text).lower()
        )
    )


# Suspicious word feature
def suspicious_words(text):

    words = [
        "urgent",
        "verify",
        "password",
        "account",
        "suspended",
        "click",
        "winner",
        "prize",
        "bank",
        "login",
        "security",
        "claim"
    ]

    text = str(text).lower()

    return sum(
        text.count(word)
        for word in words
    )


# Create features
data["url_count"] = data["text"].apply(
    count_urls
)

data["suspicious_word_count"] = data["text"].apply(
    suspicious_words
)

data["exclamation_count"] = data["text"].apply(
    lambda x: str(x).count("!")
)

data["digit_count"] = data["text"].apply(
    lambda x: sum(c.isdigit() for c in str(x))
)


# Input
X = data[
    [
        "text",
        "url_count",
        "suspicious_word_count",
        "exclamation_count",
        "digit_count"
    ]
]

y = data["label"]


# Preprocessing
preprocessor = ColumnTransformer(

    [
        (
            "text",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            ),
            "text"
        ),

        (
            "numeric",
            StandardScaler(),
            [
                "url_count",
                "suspicious_word_count",
                "exclamation_count",
                "digit_count"
            ]
        )
    ]
)


# Model
model = Pipeline(

    [
        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)


# Train
model.fit(
    X,
    y
)


print("=" * 50)
print("PHISHING EMAIL CHECKER")
print("=" * 50)


# User input
subject = input(
    "\nEnter email subject: "
)

body = input(
    "Enter email body: "
)


# Create new email
new_email = pd.DataFrame(

    [
        {
            "subject": subject,
            "body": body
        }
    ]
)

new_email["text"] = (
    new_email["subject"] +
    " " +
    new_email["body"]
)

new_email["url_count"] = (
    new_email["text"].apply(count_urls)
)

new_email["suspicious_word_count"] = (
    new_email["text"].apply(
        suspicious_words
    )
)

new_email["exclamation_count"] = (
    new_email["text"].apply(
        lambda x: str(x).count("!")
    )
)

new_email["digit_count"] = (
    new_email["text"].apply(
        lambda x: sum(
            c.isdigit()
            for c in str(x)
        )
    )
)


features = new_email[
    [
        "text",
        "url_count",
        "suspicious_word_count",
        "exclamation_count",
        "digit_count"
    ]
]


# Predict
prediction = model.predict(
    features
)[0]


probability = model.predict_proba(
    features
)[0]


confidence = max(probability) * 100


print("\nResult")
print("-" * 30)

print(
    "Email Classification:",
    prediction
)

print(
    f"Confidence: {confidence:.2f}%"
)