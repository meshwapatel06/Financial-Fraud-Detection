
import pandas as pd
import streamlit as st
import joblib

project_data = joblib.load('fraud_detection_models.pkl')

# Load training data
x_train = joblib.load("x_train_new.pkl")

# Calculate 95th percentile amount threshold
amount_threshold = x_train['amount'].quantile(0.95)

print("Amount Threshold:", amount_threshold)

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

st.markdown("""
    <style>
    .stApp {
        color: white;
        background-color: #0E1117;
    }
    .stFormSubmitButton button {
        color: #0E1117;
    }
    [data-testid="stSubheader"] {
        color: #38BDF8;
        font-size: 22px;
        font-weight: bold;
    }
    [data-testid="stMetric"] {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: #38BDF8;
        font-size: 15px;
        font-weight: bold;
    }
    [data-testid="stMetricValue"] {
        color: #FFFFFF;
    }
    [data-testid="stHeadingWithActionElements"] h3 {
        color: #38BDF8;
        font-size: 20px;
        font-weight: bold;
    }
    h1 {
        color: #38BDF8;
        font-size: 32px;
        font-weight: bold;
        text-align: center;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .stNumberInput label,
    .stSelectbox label {
    color: white;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Financial Transaction Fraud Detection")

# Load datasets
final_results = joblib.load('fraud_final_results.pkl')
test_risk_df = final_results['test_risk_df']
best_threshold = final_results['best_threshold']

print("Data Loaded Successfully!")

# Transaction Summary Cards
total_transactions = len(test_risk_df)
genuine_transactions = (test_risk_df['Actual'] == 0).sum()
fraud_transactions = (test_risk_df['Actual'] == 1).sum()

st.subheader("Transaction Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Transactions", total_transactions)
col2.metric("Genuine Transactions", genuine_transactions)
col3.metric("Fraud Transactions", fraud_transactions)

# Fraud vs Genuine and Risk Level Charts
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Fraud vs Genuine Transactions")
    transaction_counts = test_risk_df['Actual'].value_counts()
    transaction_counts = transaction_counts.rename({0: 'Genuine', 1: 'Fraud'})
    st.bar_chart(transaction_counts, height=250, width=600)

with col2:
    st.subheader("Risk Level Distribution")
    risk_counts = test_risk_df['Risk_Level'].value_counts()
    st.bar_chart(risk_counts, height=250, width=600)

with col3:
    st.subheader("Model Performance Comparison")
    model_comparison = project_data['Model_comparison']
    st.dataframe(model_comparison, use_container_width=True, height=250, width=600)

# Transaction Details and Other Summaries
col1, col2 = st.columns(2)

with col1:
    st.subheader("Transaction Details")
    st.dataframe(test_risk_df, use_container_width=True, height=420)

with col2:
    st.subheader("Fraud Detection Summary")
    predicted_genuine = (test_risk_df['Predicted'] == 0).sum()
    predicted_fraud = (test_risk_df['Predicted'] == 1).sum()

    col3, col4 = st.columns(2)
    col3.metric("Predicted Genuine", predicted_genuine)
    col4.metric("Predicted Fraud", predicted_fraud)

    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Model Prediction Summary")
        prediction_counts = test_risk_df['Predicted'].value_counts()
        st.bar_chart(prediction_counts, height=200)

    with col6:
        st.subheader("Confusion Matrix")
        confusion = pd.crosstab(
            test_risk_df['Actual'],
            test_risk_df['Predicted'],
            rownames=['Actual'],
            colnames=['Predicted']
        )
        st.dataframe(confusion, use_container_width=True, height=200)

# New Transaction Prediction
st.subheader("New Transaction Fraud Prediction")
st.write("Enter transaction details to check whether it is Genuine or Fraud.")

st.info("Behavioural features are simulated for this project demo because actual customer transaction history is not available.")

with st.form("transaction_form"):
    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=0.0
        )

        transaction_type = st.selectbox(
            "Transaction Type",
            ["deposit", "payment", "transfer", "withdrawal"]
        )

        merchant_category = st.selectbox(
            "Merchant Category",
            ["entertainment", "groceries", "online", "other",
             "retail", "travel", "utilities"]
        )

    with col2:
        location = st.selectbox(
            "Location",
            ["Dubai", "London", "Mumbai", "New York",
             "Singapore", "Sydney", "Tokyo", "Toronto"]
        )

        device_used = st.selectbox(
            "Device Used",
            ["atm", "desktop", "mobile", "pos"]
        )

        payment_channel = st.selectbox(
            "Payment Channel",
            ["ACH", "card", "digital_wallet", "wire_transfer"]
        )

    predict_button = st.form_submit_button("Predict Fraud")

# Prediction Process
if predict_button:

    # Create DataFrame with 37 features
    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=project_data['x_train_normal'].columns
    )

    # Add numerical features
    input_data['amount'] = amount

    # Simulated Behavioural Features
    time_since_last_transaction = 10.0
    spending_deviation_score = 1.0
    velocity_score = 1.0
    geo_anomaly_score = 0.0

    input_data['time_since_last_transaction'] = time_since_last_transaction
    input_data['spending_deviation_score'] = spending_deviation_score
    input_data['velocity_score'] = velocity_score
    input_data['geo_anomaly_score'] = geo_anomaly_score

    # Add transaction date features
    now = pd.Timestamp.now()

    input_data['transaction_hour'] = now.hour
    input_data['transaction_day'] = now.day
    input_data['transaction_month'] = now.month
    input_data['transaction_dayofweek'] = now.dayofweek

    # Add categorical features
    input_data[f'transaction_type_{transaction_type}'] = 1
    input_data[f'merchant_category_{merchant_category}'] = 1
    input_data[f'location_{location}'] = 1
    input_data[f'device_used_{device_used}'] = 1
    input_data[f'payment_channel_{payment_channel}'] = 1

    # Feature Scaling
    scaler = joblib.load('scaler.pkl')

    numeric_columns = [
        'amount',
        'time_since_last_transaction',
        'spending_deviation_score',
        'velocity_score',
        'geo_anomaly_score'
    ]

    input_data[numeric_columns] = scaler.transform(input_data[numeric_columns])

    # Add high_amount feature after scaling
    input_data['high_amount'] = int(input_data['amount'].iloc[0] >= amount_threshold)

    # Load Models
    IF = project_data['IF']
    LOF = project_data['LOF']
    OCSVM = project_data['OCSVM']
    x_train_normal = project_data['x_train_normal']


    # Calculate Training Anomaly Scores
    IF_train_scores = -IF.decision_function(x_train_normal)
    LOF_train_scores = -LOF.decision_function(x_train_normal)
    OCSVM_train_scores = -OCSVM.decision_function(x_train_normal)

    # Calculate New Transaction Anomaly Scores
    IF_new_score = -IF.decision_function(input_data)[0]
    LOF_new_score = -LOF.decision_function(input_data)[0]
    OCSVM_new_score = -OCSVM.decision_function(input_data)[0]

    # Calculate Individual Risk Scores
    IF_Risk = (IF_train_scores <= IF_new_score).mean() * 100
    LOF_Risk = (LOF_train_scores <= LOF_new_score).mean() * 100
    OCSVM_Risk = (OCSVM_train_scores <= OCSVM_new_score).mean() * 100

    # Calculate Final Risk Score
    Final_Risk_Score = (IF_Risk + LOF_Risk + OCSVM_Risk) / 3

    # Calculate Risk Level
    if Final_Risk_Score <= 30:
        Risk_Level = "Low"
    elif Final_Risk_Score <= 60:
        Risk_Level = "Medium"
    else:
        Risk_Level = "High"


    print("Amount:", amount)
    print("Scaled Amount:", input_data['amount'].iloc[0])
    print("High Amount:", input_data['high_amount'].iloc[0])

    print("IF Risk:", IF_Risk)
    print("LOF Risk:", LOF_Risk)
    print("OCSVM Risk:", OCSVM_Risk)

    print("Final Risk Score:", Final_Risk_Score)
    print("Best Threshold:", best_threshold)

    # Predict Fraud or Genuine
    prediction = int(Final_Risk_Score >= best_threshold)

    print("IF Risk:", IF_Risk)
    print("LOF Risk:", LOF_Risk)
    print("OCSVM Risk:", OCSVM_Risk)
    print("Final Risk Score:", Final_Risk_Score)
    print("Best Threshold:", best_threshold)

    st.write("Prediction Process Completed!")

    # Display Final Result
    st.divider()
    st.subheader("Fraud Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Final Risk Score", f"{Final_Risk_Score:.2f}%")
        st.metric("Risk Level", Risk_Level)

    with col2:
        if prediction == 1:
            st.error("Fraud Transaction Detected!")
            st.markdown("### Prediction: FRAUD")
        else:
            st.success("Transaction is Genuine")
            st.markdown("### Prediction: GENUINE")
