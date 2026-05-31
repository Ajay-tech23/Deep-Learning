#!/usr/bin/env python
# coding: utf-8

# # NEXT_WORD_PREDICTION PROJECT

# In[25]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# In[26]:


df = pd.read_csv("qoute_dataset.csv")


# In[27]:


df.head()


# In[28]:


df.shape


# In[29]:


quotes=df['quote']
quotes.head()


# In[30]:


quotes[0]


# In[31]:


quotes = quotes.str.lower()


# In[32]:


import string
translator = str.maketrans('', '', string.punctuation)
quotes = quotes.apply(lambda x: x.translate(translator))


# In[33]:


quotes.head()


# In[34]:


from tensorflow.keras.preprocessing.text import Tokenizer


# In[35]:


vocab_size = 10000
tokinizer = Tokenizer(num_words=vocab_size)
tokinizer.fit_on_texts(quotes)



# In[36]:


word_index = tokinizer.word_index
print(len(word_index))
list(word_index.items())[:10]


# In[37]:


sequence = tokinizer.texts_to_sequences(quotes)


# In[38]:


for i in range(3):
  print(quotes[i])


# In[39]:


for i in range(3):
  print(sequence[i])


# In[40]:


X = []
y = []

for seq in sequence:
  for i in range(1,len(seq)):
    input_seq = seq[:i]
    output_seq = seq[i]
    X.append(input_seq)
    y.append(output_seq)


# In[41]:


len(X)


# In[42]:


len(y)


# In[43]:


max_len = max(len(x) for x in X)
print(max_len)


# In[44]:


from tensorflow.keras.preprocessing.sequence import pad_sequences
X_padded = pad_sequences(X, maxlen=max_len, padding='pre')


# In[45]:


y = np.array(y)



# In[46]:


X_padded.shape


# In[47]:


y.shape


# In[24]:


from tensorflow.keras.utils import to_categorical
y_one_hot = to_categorical(y, num_classes=vocab_size)


# In[ ]:




