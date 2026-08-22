import requests

url = "http://localhost:9696/predict"

customer = {
    'gender': 'female',
    'seniorcitizen': 0,
    'partner': 'yes',
    'dependents': 'no',
    'phoneservice': 'no',
    'multiplelines': 'no_phone_service',
    'internetservice': 'dsl',
    'onlinesecurity': 'no',
    'onlinebackup': 'yes',
    'deviceprotection': 'no',
    'techsupport': 'no',
    'streamingtv': 'no',
    'streamingmovies': 'no',
    'contract': 'month-to-month',
    'paperlessbilling': 'yes',
    'paymentmethod': 'electronic_check',
    'tenure': 10,
    'monthlycharges': 29.85,
    'totalcharges': 29.85
}

print("Sending request to:", url)
print("Customer data being sent:")
print(customer)

response = requests.post(url, json=customer)

print("\nHTTP status code:", response.status_code)

result = response.json()
print("Prediction result:", result)

if result.get('churn'):
    print(f"\n Customer is predicted to CHURN (probability: {result['churn_probability']:.2%})")
else:
    print(f"\n Customer is predicted to STAY (churn probability: {result['churn_probability']:.2%})")