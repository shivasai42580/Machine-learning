'''
   @author:G.Shiva Sai
'''

import numpy as np
import pandas as pd
import pickle
from flask import Flask,request

app=Flask(__name__)

pickle_in=open("linear_wine_model.pkl","rb")
classifier=pickle.load(pickle_in)

@app.route('/')
def welcome():
    return "Welcome All"

@app.route('/predict',methods=["Get"])
def predict_note_authentication():
    '''
      ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
       'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
       'pH', 'sulphates', 'alcohol']
    '''
    input_cols=['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
                'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
                 'pH', 'sulphates', 'alcohol']
    
    list1=[]
    for i in input_cols:
        val=request.args.get(i)
        list1.append(eval(val))
    prediction=classifier.predict([list1]) 
    print(prediction)
    return "Hello the answer is"+str(prediction)

@app.route('/predict_file',methods=['Post'])
def predict_note_file():
    df_test=pd.read_csv(request.files.get("file"))
    prediction=classifier.predict(df_test)
    return str(list(prediction))

if __name__=='__main__':
    app.run(host='0.0.0.0',port=8000)