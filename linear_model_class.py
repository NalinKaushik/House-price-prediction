import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

class SimpleLinearModel:
    def __init__(self,name):
        self.name = name
        self.model = LinearRegression()
        self.trained = False
    
    def load_data(self,filepath):
        self.data = pd.read_csv(filepath)
        self.data['Location'] = self.data['Location'].astype('category').cat.codes
        self.data['Condition'] = self.data['Condition'].astype('category').cat.codes
        self.data['Garage'] = self.data['Garage'].astype('category').cat.codes
        self.data['Area'] = self.data['Area']/self.data['Area'].abs().max()
        self.data['YearBuilt'] = self.data['YearBuilt']/self.data['YearBuilt'].abs().max()
        self.data['Price'] = self.data['Price']/self.data['Price'].abs().max()
        self.data = self.data.drop('Id', axis=1)
        self.X = self.data.drop('Price', axis=1)
        self.Y = self.data['Price']
        print(self.data.head())
        

    
    def train(self,test_size=0.4,random_state=33):
        X_train, X_test, Y_train, Y_test = train_test_split(self.X, self.Y, test_size=test_size, random_state=random_state)
        self.model.fit(X_train, Y_train)
        self.trained = True
        self.X_test = X_test
        self.Y_test = Y_test
        print("Model Trained")



    def evaluate(self):
        if not self.trained:
            raise Exception("Model not trained yet")
        Y_pred = self.model.predict(self.X_test)
        mse = mean_squared_error(self.Y_test, Y_pred)
        print(f"Mean Squared Error: {mse}")
        return mse
    def predict(self, X_new):
        if not self.trained:
            raise Exception ("Model not trained yet")
        
        return self.model.predict(X_new)
        
model = SimpleLinearModel("House Price Predictor")