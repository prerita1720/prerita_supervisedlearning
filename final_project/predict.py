import joblib
import pandas as pd

model = joblib.load("house_price_model.pkl")
houses = pd.read_csv("sample_houses.csv")

predicted = model.predict(houses.drop(columns="SalePrice"))

result = pd.DataFrame({
    "Id": houses["Id"],
    "Actual Price": houses["SalePrice"],
    "Predicted Price": predicted.round(0)
})
print(result.to_string(index=False))