# notebooks/quick_eda.py
import pandas as pd
train = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv")
test = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Price stats:\n", train["price"].describe())

# check missing images
print("Train missing image_links:", train['image_link'].isna().sum())
print("Test missing image_links:", test['image_link'].isna().sum())

# top tokens in catalog_content (very rough)
from collections import Counter
import re
def top_tokens(series, n=30):
    cnt = Counter()
    for s in series.fillna("").astype(str).values[:20000]:
        s = re.sub(r'[^A-Za-z0-9 ]+', ' ', s.lower())
        cnt.update(s.split())
    return cnt.most_common(n)

print("Top tokens in train catalog_content:", top_tokens(train['catalog_content']))
