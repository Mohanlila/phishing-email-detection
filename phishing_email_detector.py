import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

DATA_FILE = "emails.csv"

data = pd.read_csv(DATA_FILE)

print("=" * 60)
print("PHISHING EMAIL DETECTION MODEL")
print("=" * 60)

print("\nDataset:")
print(data.head())

print("\nDataset Size:")
print(data.shape)


# --------------------------------------------------
# 2. FEATURE EXTRACTION FUNCTIONS
# --------------------------------------------------

def count_urls(text):
    """
    Count URLs present in an email.
    """
    return len(
        re.findall(
            r"https?://|www\.",
            str(text).lower()
        )
    )


def count_suspicious_words(text):
    """
    Count common phishing-related words.
    """

    suspicious_words = [
        "urgent",
        "verify",
        "verification",
        "password",
        "account",
        "suspended",
        "click",
        "winner",
        "prize",
        "confirm",
        "immediately",
        "bank",
        "login",
        "security",
        "locked",
        "claim"
    ]

    text = str(text).lower()

    count = 0

    for word in suspicious_words:
        count += text.count(word)

    return count


def count_exclamation(text):
    """
    Count exclamation marks.
    """
    return str(text).count("!")


def count_digits(text):
    """
    Count numbers/digits in an email.
    """
    return sum(
        character.isdigit()
        for character in str(text)
    )


# --------------------------------------------------
# 3. CREATE FEATURES
# --------------------------------------------------

data["subject"] = data["subject"].fillna("")
data["body"] = data["body"].fillna("")

data["text"] = (
    data["subject"] +
    " " +
    data["body"]
)

data["url_count"] = data["text"].apply(count_urls)

data["suspicious_word_count"] = (
    data["text"].apply(count_suspicious_words)
)

data["exclamation_count"] = (
    data["text"].apply(count_exclamation)
)

data["digit_count"] = (
    data["text"].apply(count_digits)
)


# --------------------------------------------------
# 4. DISPLAY FEATURES
# --------------------------------------------------

print("\nExtracted Features:")

print(
    data[
        [
            "text",
            "url_count",
            "suspicious_word_count",
            "exclamation_count",
            "digit_count",
            "label"
        ]
    ].head()
)


# --------------------------------------------------
# 5. INPUT AND OUTPUT
# --------------------------------------------------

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


# --------------------------------------------------
# 6. TRAIN TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining Emails:", len(X_train))
print("Testing Emails :", len(X_test))


# --------------------------------------------------
# 7. TF-IDF TEXT FEATURE EXTRACTION
# --------------------------------------------------

tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=3000
)


# --------------------------------------------------
# 8. PREPROCESSOR
# --------------------------------------------------

preprocessor = ColumnTransformer(

    transformers=[

        (
            "text",
            tfidf,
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


# --------------------------------------------------
# 9. MACHINE LEARNING MODEL
# --------------------------------------------------

model = Pipeline(

    steps=[

        (
            "features",
            preprocessor
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )

    ]
)


# --------------------------------------------------
# 10. TRAIN MODEL
# --------------------------------------------------

print("\nTraining the model...")

model.fit(
    X_train,
    y_train
)

print("Model training completed!")


# --------------------------------------------------
# 11. PREDICTION
# --------------------------------------------------

y_pred = model.predict(X_test)


# --------------------------------------------------
# 12. ACCURACY
# --------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)

print(
    "MODEL ACCURACY: "
    f"{accuracy * 100:.2f}%"
)


# --------------------------------------------------
# 13. CLASSIFICATION REPORT
# --------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# --------------------------------------------------
# 14. CONFUSION MATRIX
# --------------------------------------------------

labels = [
    "Safe",
    "Phishing"
]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nConfusion Matrix:")

print(cm)


# --------------------------------------------------
# 15. DISPLAY CONFUSION MATRIX
# --------------------------------------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot()

plt.title(
    "Phishing Email Detection - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=200
)

plt.show()


# --------------------------------------------------
# 16. PREDICT A NEW EMAIL
# --------------------------------------------------

def predict_email(
    subject,
    body
):

    sample = pd.DataFrame(

        [
            {
                "subject": subject,
                "body": body,
                "label": "Safe"
            }
        ]

    )

    sample["text"] = (
        sample["subject"] +
        " " +
        sample["body"]
    )

    sample["url_count"] = (
        sample["text"].apply(count_urls)
    )

    sample["suspicious_word_count"] = (
        sample["text"].apply(
            count_suspicious_words
        )
    )

    sample["exclamation_count"] = (
        sample["text"].apply(
            count_exclamation
        )
    )

    sample["digit_count"] = (
        sample["text"].apply(
            count_digits
        )
    )

    features = sample[
        [
            "text",
            "url_count",
            "suspicious_word_count",
            "exclamation_count",
            "digit_count"
        ]
    ]

    prediction = model.predict(
        features
    )[0]

    probability = model.predict_proba(
        features
    )[0]

    confidence = max(probability) * 100

    print("\n" + "=" * 60)
    print("NEW EMAIL PREDICTION")
    print("=" * 60)

    print("Subject:", subject)

    print("Prediction:", prediction)

    print(
        f"Confidence: {confidence:.2f}%"
    )

    return prediction


# --------------------------------------------------
# 17. TEST NEW EMAIL
# --------------------------------------------------

predict_email(

    "Urgent account verification required",

    """
    Your account will be suspended today.
    Verify your password immediately at
    http://secure-login-example.com
    """
)