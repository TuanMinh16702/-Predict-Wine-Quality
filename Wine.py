import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import StandardScaler
import pickle
# Đọc dữ liệu
red = pd.read_csv('winequality-red.csv', sep=';')
white = pd.read_csv('winequality-white.csv', sep=';')

# Hàm tiền xử lý (áp dụng cho cả red và white)
def preprocess_data(df):
    X = df.drop('quality', axis=1)
    y = df['quality']
    return train_test_split(X, y, test_size=0.2, random_state=43)

X_train_red, X_test_red, y_train_red, y_test_red = preprocess_data(red)
X_train_white, X_test_white, y_train_white, y_test_white = preprocess_data(white)

lr_model_red = LinearRegression()
lr_model_white = LinearRegression()

# Train
lr_model_red.fit(X_train_red, y_train_red)
lr_model_white.fit(X_train_white, y_train_white)

# Predict
pred_red_lr = lr_model_red.predict(X_test_red)
pred_white_lr = lr_model_white.predict(X_test_white)

# Đánh giá bằng MSE
mse_red = mean_squared_error(y_test_red, pred_red_lr)
mse_white = mean_squared_error(y_test_white, pred_white_lr)

# Chuyển nhãn thành nhị phân: 1 (good wine) nếu quality >= 7, else 0
y_train_red_bin = (y_train_red >= 6).astype(int)
y_test_red_bin = (y_test_red >= 6).astype(int)
y_train_white_bin = (y_train_white >= 6).astype(int)
y_test_white_bin = (y_test_white >= 6).astype(int)

# Logistic Regression
log_model_red = LogisticRegression(max_iter=1000)
log_model_white = LogisticRegression(max_iter=1000)

log_model_red.fit(X_train_red, y_train_red_bin)
log_model_white.fit(X_train_white, y_train_white_bin)

# Predict
pred_red_log = log_model_red.predict(X_test_red)
pred_white_log = log_model_white.predict(X_test_white)

# Accuracy
acc_red = accuracy_score(y_test_red_bin, pred_red_log)
acc_white = accuracy_score(y_test_white_bin, pred_white_log)

results = pd.DataFrame({
    'Dataset': ['Red Wine', 'White Wine'],
    'Linear Regression (MSE)': [round(mse_red, 4), round(mse_white, 4)],
    'Logistic Regression (Accuracy)': [round(acc_red, 4), round(acc_white, 4)]
})

print(results)
with open("LRredwine.pkl","wb") as a:
    pickle.dump(lr_model_red,a)

with open("LRwhitewine.pkl","wb") as b:
    pickle.dump(lr_model_white,b)

with open("LGredwine.pkl","wb") as c:
    pickle.dump(log_model_red,c)

with open("LGwhitewine.pkl","wb") as d:
    pickle.dump(log_model_white,d)