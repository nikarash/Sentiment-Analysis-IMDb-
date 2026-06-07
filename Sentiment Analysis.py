import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


class SentimentAnalyzer:

    def __init__(self, data_path, max_features=5000):
        self.data_path = data_path
        self.max_features = max_features

        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self.model = LogisticRegression(max_iter=1000)

        self.X = None
        self.y = None

    def load_data(self):
        texts = []
        labels = []

        for label in ["pos", "neg"]:
            folder = os.path.join(self.data_path, label)

            for file_name in os.listdir(folder):
                file_path = os.path.join(folder, file_name)

                with open(file_path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
                    labels.append(1 if label == "pos" else 0)

        self.X = texts
        self.y = labels

    def prepare_data(self):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.2,
            random_state=42
        )

        self.X_train_vec = self.vectorizer.fit_transform(self.X_train)
        self.X_test_vec = self.vectorizer.transform(self.X_test)

    def train(self):
        self.model.fit(self.X_train_vec, self.y_train)

    def evaluate(self):
        predictions = self.model.predict(self.X_test_vec)

        print(
            classification_report(
                self.y_test,
                predictions
            )
        )

    def predict(self, text):
        vector = self.vectorizer.transform([text])

        prediction = self.model.predict(vector)[0]

        return "Positive 👍" if prediction == 1 else "Negative 👎"