import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
iris_dataset=pd.read_csv('cars (1).csv')
print(iris_dataset.head())
print(iris_dataset)
print(iris_dataset.describe())
print(iris_dataset.columns)
## standared  scaler
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
scaler.fit(iris_dataset)
print(scaler.mean_)
print(scaler.scale_)
print(scaler.scale_[0])
iris_dataset=scaler.transform(iris_dataset)
print( 'scaler.score',scaler.inverse_transform(iris_dataset))
## PCA cluster Algorithm Graph and split definition
from sklearn.decomposition import PCA
pca=PCA(n_components=2)
pca_scaled=pca.fit_transform(iris_dataset)
print('pca_scaled',pca_scaled)
plt.scatter(pca_scaled[:,0],pca_scaled[:,1],color='red',marker='o')
plt.title('PCA Graph Distribution Cluster Algorithm',fontsize=20,fontweight='bold',color='aqua')
plt.xlabel('Component 1',fontsize=20,fontweight='bold')
plt.ylabel('Component 2',fontsize=20,fontweight='bold')
#plt.boxplot(iris_dataset,vert=False)
plt.show()