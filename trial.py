import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('Customers.csv')

# Assesing data

# print(df.duplicated().sum()) # output : 0
# print(df.isna().sum()) # output : profession has 35 null vals 

# # Finding Outliers 
# features_name = ['Annual Income ($)', 'Spending Score (1-100)', 'Family Size','Work Experience']
# features = df[features_name]

# outliers_index = []

# for column in features_name:
#     # Calculate IQR
#     Q1 = features[column].quantile(0.25)
#     Q3 = features[column].quantile(0.75)
#     IQR = Q3 - Q1

#     # Identify outliers
#     lower_bound = Q1 - 1.5 * IQR
#     upper_bound = Q3 + 1.5 * IQR

#     outliers = features[(features[column] < lower_bound) | (features[column] > upper_bound)]
    
#     for idx in outliers.index:
#         if idx not in outliers_index:
#             outliers_index.append(idx)
    
#     print(f"Number of outliers in {column}: {len(outliers)}")

# sns.barplot(x=df['Profession'].index, y=df['Profession'].values,errorbar=None)
# plt.title('Profession Distribution')
# plt.xlabel('Count')
# plt.ylabel('Profession')
# plt.show()
# This shows us that executive is the most repeating proffesion

# # df['Profession'].fillna(df['Profession'].mode()[0], inplace=True) # doesnt work
df.fillna({'Profession': df['Profession'].mode()[0] }, inplace=True) # this works it fills the nan proffesions with first mode
# print(df.isna().sum())

# sns.barplot(x=df['Gender'].index, y=df['Gender'].values)
# plt.title('Gender Distribution')
# plt.xlabel('Count')
# plt.ylabel('Gender')
# plt.show() # This barplot shows male data is slightly more than female data

# sns.histplot(df['Age'], kde=True, bins=25)
# plt.title('Age Distribution')
# plt.show()

# sns.histplot(df['Annual Income ($)'], kde=True, bins=25)
# plt.title('Annual Income Distribution')
# plt.show()

# sns.histplot(df['Spending Score (1-100)'], kde=True, bins=25)
# plt.title('Spending Score Distribution')
# plt.show()

# sns.barplot(x=df['Profession'].index, y=df['Profession'].values)
# plt.title('Profession Distribution')
# plt.xlabel('Count')
# plt.ylabel('Profession')
# plt.show()

# sns.histplot(df['Work Experience'], kde=True, bins=25)
# plt.title('Work Experience Distribution')
# plt.show()

# sns.histplot(df['Family Size'], kde=True, bins=25)
# plt.title('Family Size Distribution')
# plt.show()

# Data Normalization

features = df[['Annual Income ($)', 'Spending Score (1-100)']]
scaler = MinMaxScaler()
features_norm = scaler.fit_transform(features)
features_norm = pd.DataFrame(features_norm, columns=features.columns)
# print(f"Peak to Peak range by column in Raw        :\n{np.ptp(features,axis=0)}")   
# print(f"Peak to Peak range by column in Normalized :\n{np.ptp(features_norm,axis=0)}")

# print(features_norm.describe())

# plt.figure(figsize=(12,9))
# plt.scatter(features_norm['Annual Income ($)'], features_norm['Spending Score (1-100)'])
# plt.title('Raw Data')
# plt.xlabel('Annual Income ($)')
# plt.ylabel('Spending Score (1-100)')
# plt.show()

