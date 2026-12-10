
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

model = joblib.load("customer_churn_model.pkl")

DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# ---------------- COMMON FUNCTIONS ----------------

def prepare_customer_data(data):

    data = data.copy()

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Medium", "Long", "Loyal"]
    )

    data["AverageMonthlySpend"] = (
        data["TotalCharges"] / data["tenure"].replace(0, np.nan)
    )

    data["HasFamily"] = (
        (data["Partner"] == "Yes") |
        (data["Dependents"] == "Yes")
    ).astype(int)

    return data


def load_dataset():

    if not os.path.exists(DATA_PATH):
        return None

    return pd.read_csv(DATA_PATH)


# ---------------- SIDEBAR ----------------

st.sidebar.title("📊 Churn Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Churn Prediction",
        "Data Analysis",
        "Model Performance"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Customer Churn Prediction Project")


# =====================================================
# PAGE 1: HOME
# =====================================================

if page == "Home":

    st.title("📊 Customer Churn Prediction System")

    st.subheader("Welcome to Customer Churn Analytics")

    st.write(
        "This application uses Machine Learning to predict "
        "whether a telecom customer is likely to leave the company."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Project Type", "Machine Learning")
    col2.metric("Domain", "Telecommunications")
    col3.metric("Application", "Churn Prediction")

    st.subheader("Project Objectives")

    st.markdown("""
    - Predict customers who are likely to churn.
    - Understand customer behaviour.
    - Explore customer churn patterns.
    - Evaluate the trained machine learning model.
    """)

    st.info(
        "Use the navigation menu on the left to explore the application."
    )


# =====================================================
# PAGE 2: CHURN PREDICTION
# =====================================================

elif page == "Churn Prediction":

    st.title("🔮 Customer Churn Prediction")

    st.write("Enter customer information to predict churn.")

    st.divider()

    with st.form("customer_form"):

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

            tenure = st.number_input(
                "Tenure (Months)", 0, 72, 12
            )

            phone = st.selectbox("Phone Service", ["Yes", "No"])

            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:

            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Churn",
            use_container_width=True
        )

    if submitted:

        tenure_group = pd.cut(
            [tenure],
            bins=[-1, 12, 24, 48, 72],
            labels=["New", "Medium", "Long", "Loyal"]
        )[0]

        avg_spend = total / tenure if tenure > 0 else np.nan

        has_family = int(
            partner == "Yes" or dependents == "Yes"
        )

        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "TenureGroup": tenure_group,
            "AverageMonthlySpend": avg_spend,
            "HasFamily": has_family
        }])

        prediction = model.predict(customer_data)[0]
        probabilities = model.predict_proba(customer_data)[0]

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Retained Probability",
            f"{probabilities[0] * 100:.2f}%"
        )

        col2.metric(
            "Churn Probability",
            f"{probabilities[1] * 100:.2f}%"
        )

        if prediction == 1:
            st.error("⚠️ Customer is likely to Churn")
        else:
            st.success("✅ Customer is likely to Stay")


# =====================================================
# PAGE 3: DATA ANALYSIS
# =====================================================

elif page == "Data Analysis":

    st.title("📈 Customer Data Analysis")

    df = load_dataset()

    if df is None:

        st.warning(
            "Dataset not found. Upload the CSV file into the "
            "same folder as app.py."
        )

    else:

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Customers", len(df))
        col2.metric("Total Columns", len(df.columns))
        col3.metric(
            "Churned Customers",
            int((df["Churn"] == "Yes").sum())
        )

        st.divider()

        st.subheader("Churn Distribution")

        churn_counts = df["Churn"].value_counts()

        fig, ax = plt.subplots()

        ax.pie(
            churn_counts,
            labels=churn_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Customer Churn Distribution")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Churn by Contract")

        contract_data = pd.crosstab(
            df["Contract"],
            df["Churn"]
        )

        st.bar_chart(contract_data)

        st.subheader("Monthly Charges by Churn")

        fig, ax = plt.subplots()

        for churn_status in ["Yes", "No"]:

            values = df.loc[
                df["Churn"] == churn_status,
                "MonthlyCharges"
            ]

            ax.hist(
                values,
                alpha=0.5,
                label=churn_status,
                bins=20
            )

        ax.set_xlabel("Monthly Charges")
        ax.set_ylabel("Number of Customers")
        ax.legend(title="Churn")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Dataset Preview")

        st.dataframe(df.head(10), use_container_width=True)


# =====================================================
# PAGE 4: MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("🎯 Model Performance Evaluation")

    df = load_dataset()

    if df is None:

        st.warning("Dataset not found.")

    else:

        st.write(
            "The following metrics are calculated by evaluating "
            "the saved model against the available labelled dataset."
        )

        try:

            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                confusion_matrix,
                classification_report
            )

            evaluation_df = df.copy()

            evaluation_df = evaluation_df.drop(
                columns=["customerID"],
                errors="ignore"
            )

            evaluation_df = prepare_customer_data(
                evaluation_df
            )

            evaluation_df = evaluation_df.dropna(
                subset=["TotalCharges"]
            )

            y_true = (
                evaluation_df["Churn"]
                .map({"No": 0, "Yes": 1})
            )

            X_test = evaluation_df.drop(
                columns=["Churn"]
            )

            valid = y_true.notna()

            X_test = X_test.loc[valid]
            y_true = y_true.loc[valid].astype(int)

            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(
                y_true, y_pred, zero_division=0
            )
            recall = recall_score(
                y_true, y_pred, zero_division=0
            )
            f1 = f1_score(
                y_true, y_pred, zero_division=0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
            col2.metric("Precision", f"{precision * 100:.2f}%")
            col3.metric("Recall", f"{recall * 100:.2f}%")
            col4.metric("F1 Score", f"{f1 * 100:.2f}%")

            st.divider()

            st.subheader("Confusion Matrix")

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            )

            fig, ax = plt.subplots()

            ax.imshow(cm)

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])

            ax.set_xticklabels(["Stay", "Churn"])
            ax.set_yticklabels(["Stay", "Churn"])

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix")

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j, i, cm[i, j],
                        ha="center",
                        va="center"
                    )

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Classification Report")

            report = classification_report(
                y_true,
                y_pred,
                target_names=["Stay", "Churn"],
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).transpose(),
                use_container_width=True
            )

        except Exception as e:

            st.error(
                "Could not calculate model performance. "
                "Please check that the dataset features match "
                "the features used during model training."
            )

            st.code(str(e))
