import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm

# ------------------------------
# 1. Load Data
# ------------------------------
train = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv")
test = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# ------------------------------
# 2. Initialize Sentence-BERT
# ------------------------------
model_text = SentenceTransformer('all-MiniLM-L6-v2')

# ------------------------------
# 3. Convert text to embeddings
# ------------------------------
print("Generating train embeddings...")
train_emb = model_text.encode(
    train['catalog_content'].astype(str).tolist(),
    batch_size=64,
    show_progress_bar=True
)

print("Generating test embeddings...")
test_emb = model_text.encode(
    test['catalog_content'].astype(str).tolist(),
    batch_size=64,
    show_progress_bar=True
)

# ------------------------------
# 4. Train/Validation Split
# ------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    train_emb, train['price'].values, test_size=0.2, random_state=42
)

dtrain = lgb.Dataset(X_train, label=y_train)
dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

# ------------------------------
# 5. LightGBM Parameters
# ------------------------------
params = {
    'objective': 'regression',
    'metric': 'mae',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 64,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1
}

# ------------------------------
# 6. Train Model
# ------------------------------
model = lgb.train(
    params,
    dtrain,
    valid_sets=[dval],
    num_boost_round=2000,
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
)

# ------------------------------
# 7. Validation Performance
# ------------------------------
val_pred = model.predict(X_val, num_iteration=model.best_iteration)
mae = mean_absolute_error(y_val, val_pred)
print(f"Validation MAE: {mae:.4f}")

# ------------------------------
# 8. Predict on Test Data
# ------------------------------
test_pred = model.predict(test_emb, num_iteration=model.best_iteration)
test_pred = np.maximum(test_pred, 0.0)

# ------------------------------
# 9. Save Output File
# ------------------------------
submission = pd.DataFrame({
    'sample_id': test['sample_id'],
    'price': test_pred
})

submission.to_csv("test_out.csv", index=False)
print("✅ test_out.csv created successfully!")
