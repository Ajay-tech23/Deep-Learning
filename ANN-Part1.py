#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# In[2]:


# -------------------------------
# Scikit-Learn (Machine Learning utilities)
# -------------------------------
from sklearn.model_selection import train_test_split
#  Splits the dataset into training and testing sets to evaluate model performance.

from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder: Converts categorical labels (e.g., "cat", "dog") into numeric values.
# StandardScaler: Normalizes/standardizes numerical features so they have mean=0 and variance=1.

from sklearn.linear_model import Perceptron
# A simple linear classifier (single-layer neural network). Good for binary classification tasks.

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# accuracy_score: Measures how many predictions are correct.
# classification_report: Shows precision, recall, and F1-score for each class.
# confusion_matrix: Shows where the model is making correct vs wrong predictions.

# -------------------------------
# TensorFlow / Keras (Deep Learning utilities)
# -------------------------------
import tensorflow as tf

from tensorflow.keras.models import Sequential
# Lets you build a neural network layer-by-layer in a linear fashion.

from tensorflow.keras.layers import Dense
# Fully connected layer (every neuron connects to every neuron in the next layer).

from tensorflow.keras.layers import Dropout
# Randomly drops some neurons during training to prevent overfitting.

from tensorflow.keras.utils import to_categorical
# 👉 Converts class labels (like 0, 1, 2) into one-hot encoded format (e.g., [1,0,0], [0,1,0]).



# In[6]:


df=sns.load_dataset(r'iris')
df


# In[8]:


df['species'].value_counts()


# In[9]:


df.info()


# In[11]:


sns.pairplot(df,hue ='species')


# In[13]:


X = df.drop(columns= ['species'],axis = 1 )
y = df['species']


# In[14]:


encoder = LabelEncoder()
y_int = encoder.fit_transform(y)


# In[15]:


y_int


# In[16]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y_int, test_size=0.2, random_state=42,stratify=y_int)


# In[17]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)


# In[18]:


per = Perceptron(max_iter = 1000,random_state=42)
per.fit(X_train_scaled, y_train)


# In[19]:


y_pred_percep = per.predict(X_test_scaled)


# In[20]:


accuracy_score(y_test,y_pred_percep)


# In[21]:


print(classification_report(y_test,y_pred_percep))


# In[24]:


y_train_cat = to_categorical(y_train,num_classes = 3)
y_test_cat = to_categorical(y_test,num_classes = 3)
y_train_cat


# In[23]:


model = Sequential([
    Dense(16,input_dim = 4,activation='relu'),
    Dense(8,activation='relu'),
    Dense(3,activation='softmax')
])


# In[25]:


model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


# In[26]:


history = model.fit(X_train_scaled,y_train_cat,
                    epochs = 100,batch_size= 8, validation_split = 0.2,verbose = 1)


# In[27]:


loss, acc = model.evaluate(X_test_scaled, y_test_cat, verbose=1)
print(acc)


# In[28]:


plt.figure(figsize = (10,4))
plt.plot(history.history['accuracy'],label = "train Acc")
plt.plot(history.history['val_accuracy'],label = "val Acc")


# In[ ]:




