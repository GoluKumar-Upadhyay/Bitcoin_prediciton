from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)


model = joblib.load(os.path.join('model', 'dt_model.pkl'))
scaler = joblib.load(os.path.join('model', 'scaler.pkl'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        
        open_ = float(request.form['open'])
        high = float(request.form['high'])
        low = float(request.form['low'])
        volume = float(request.form['volume'])
        year = int(request.form['year'])
        month = int(request.form['month'])
        day = int(request.form['day'])
        is_quarter_end = int(request.form['is_quarter_end'])

        
        features = np.array([[open_, high, low, volume, year, month, day, is_quarter_end]])
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)[0]

        return render_template('index.html', prediction=f"📈 Predicted Closing Price: ₹{prediction:.2f}")

    except Exception as e:
        return render_template('index.html', prediction=f"⚠️ Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
