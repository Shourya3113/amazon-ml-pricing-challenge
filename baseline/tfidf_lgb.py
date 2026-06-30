import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

# ------------------------------
# Step 1: Load Data
# ------------------------------
train = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv")
test = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# ------------------------------
# Step 2: Extract text column
# ------------------------------
train_texts = train['catalog_content'].astype(str)
test_texts = test['catalog_content'].astype(str)

# ------------------------------
# Step 3: TF-IDF Vectorization
# ------------------------------
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(train_texts)
X_test_tfidf = tfidf.transform(test_texts)
y_train = train['price']

print("TF-IDF features shape:", X_train_tfidf.shape)

# ------------------------------
# Step 4: Train/Validation Split
# ------------------------------
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_tfidf, y_train, test_size=0.2, random_state=42
)

dtrain = lgb.Dataset(X_tr, label=y_tr)
dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

# ------------------------------
# Step 5: LightGBM Parameters
# ------------------------------
params = {
    'objective': 'regression',
    'metric': 'mae',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 64,
    'max_depth': -1,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1
}

# ------------------------------
# Step 6: Train Model
# ---
