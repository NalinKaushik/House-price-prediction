import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv('./House_price_dataset.csv')
print(df['Location'].dtype == 'object')  # Check if 'Location' is of object type
X = df.drop('Price', axis=1)
Y = df['Price']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
X_train['Location'] = X_train['Location'].astype('category').cat.codes
X_train['Condition'] = X_train['Condition'].astype('category').cat.codes
X_train['Garage'] = X_train['Garage'].astype('category').cat.codes
X_train = X_train.drop('Id', axis=1)
X_train['Area'] = X_train['Area']/X_train['Area'].abs().max()
X_train['YearBuilt'] = X_train['YearBuilt']/X_train['YearBuilt'].abs().max()

print(X_train)  # Print first 5 rows of training features