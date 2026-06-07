import pandas as pd
import numpy as np

np.random.seed(42)

n = 200

data = {
    "CustomerID": range(1, n + 1),
    "Gender": np.random.choice(["Male", "Female"], n),
    "Age": np.random.randint(18, 70, n),
    "Annual Income (k$)": np.random.randint(15, 140, n),
    "Spending Score (1-100)": np.random.randint(1, 101, n)
}

df = pd.DataFrame(data)

df.to_csv("dataset/Mall_Customers.csv", index=False)

print("Dataset created successfully!")