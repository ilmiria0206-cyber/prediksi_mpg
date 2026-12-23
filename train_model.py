from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent
df = pd.read_csv(BASE_DIR / "dataset/mpg.csv")

X = df[["displ", "cyl", "cty"]]
y = df["hwy"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

print("MAE :", round(mean_absolute_error(y_test, pred), 4))
print("RMSE:", round(mean_squared_error(y_test, pred) ** 0.5, 4))
print("R2  :", round(r2_score(y_test, pred), 4))

joblib.dump(model, BASE_DIR / "model_mpg.pkl")
print("Model berhasil disimpan sebagai model_mpg.pkl")
