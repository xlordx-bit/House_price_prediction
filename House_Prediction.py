import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px


def generate_house_data(n_sample=100):
    np.random.seed(42)
    size = np.random.normal(1500, 500, n_sample) 
    price = size*50 + np.random.normal(0, 100, n_sample)
    return pd.DataFrame({"Size":size, "Price":price})
def train_model():
    df = generate_house_data(n_sample=100)
    X  = df[["Size"]]
    y = df["Price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def main():
    st.title(" House Price Prediction")
    
    st.write("put in your house size to predict the price")
    
    model  = train_model()
    
    size = st.number_input("house size", min_value=500, max_value=3000, value = 1500)
    if st.button("predict price"):
        predicted_price = model.predict([[size]])
        st.success(f"the predicted price for a house of size {size} is ${predicted_price[0]:.2f}")
        
        df = generate_house_data(n_sample=500)
        
        fig = px.scatter(df,x="Size", y="Price", title="House Size vs Price")
        fig.add_scatter(x=[size], y=predicted_price, mode='markers', marker=dict(color='red', size=10), name='Predicted Price')
        
        st.plotly_chart(fig)
        
if __name__ == "__main__":
    main()