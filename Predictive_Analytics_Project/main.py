import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# Load dataset
data = pd.read_csv("sales.csv")

# Display first rows
print(data.head())

# Convert months into numbers
data['month_num'] = range(1, len(data) + 1)

# Features and target
X = data[['month_num']]
y = data['passengers']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict future values
future_months = np.array([[145], [146], [147], [148], [149]])
predictions = model.predict(future_months)

print("\nFuture Predictions:")
print(predictions)

# Plot actual data
plt.scatter(data['month_num'], y, label='Actual Data')

# Plot prediction line
plt.plot(data['month_num'], model.predict(X), color='red', label='Prediction Line')

# Plot future predictions
plt.scatter(future_months, predictions, color='green', label='Future Predictions')

plt.xlabel("Month Number")
plt.ylabel("Passengers")
plt.title("Predictive Analytics Using Historical Data")
plt.legend()

plt.show()