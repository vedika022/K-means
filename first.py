from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import pandas as pd
import kagglehub

# Download latest version

path = kagglehub.dataset_download("datascientistanna/customers-dataset")
# print("Path to dataset files:", path)

df = pd.read_csv('Customers.csv')
df.info()
print(df.tail())

# X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'], c= 'green',marker = 'x', s=50)
# plt.xlabel("Annual Income (k$)")
# plt.ylabel('Spending Score (1-100)')
# plt.title("Annual Income vs Spending Score")
# plt.grid()
# plt.show()