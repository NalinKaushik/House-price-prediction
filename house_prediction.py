import joblib



from linear_model_class import model
model.load_data('./House_price_dataset.csv')
model.train()
model.evaluate()



file = "house_price_model.joblib"
joblib.dump(model, filename=file)
print(f"Model saved to {file}")
