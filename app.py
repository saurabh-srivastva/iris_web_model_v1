import streamlit as st
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier , GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os
import io
#page title and configuration
st.set_page_config(page_title="Iris Flower Classifier", layout="wide")
st.title("Iris Flower Classifier Application")

#load dateset
@st.cache_data
def load_data():
    iris = datasets.load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")
    return X, y, iris.target_names

X, y, target_names = load_data()


#side bar for navigationand control 

st.sidebar.header("model and navigation")

model_name = st.sidebar.selectbox("choose model",
                                    ["Logistic Regression",
                                   "Random Forest Classifier",
                                   "Gradient Boosting Classifier",
                                   "Support Vector Machine",
                                   "K-Nearest Neighbors"])

test_size = st.sidebar.slider("Test Set Size in %" , 10, 50, 20)/100.0
scale_data = st.sidebar.checkbox("Standardize features", value=True)

#hyperparameter settings  and selections 
st.sidebar.markdown("### Hyperparameters")
if model_name == "Logistic Regression":
    C = st.sidebar.slider("Inverse regularization (C)", 0.01, 10.0, 1.0)
    solver = st.sidebar.selectbox("Solver", ["lbfgs", "liblinear"])
elif model_name == "Random Forest Classifier":
    n_estimators = st.sidebar.slider("n_estimators", 10, 200, 100)
    max_depth = st.sidebar.slider("max_depth (None=0)", 0, 20, 0)
    if max_depth == 0:
        max_depth = None
elif model_name == "Support Vector Machine":
    C = st.sidebar.slider("C (regularization)", 0.01, 10.0, 1.0)
    kernel = st.sidebar.selectbox("kernel", ["rbf", "linear", "poly"])
elif model_name == "K-Nearest Neighbors":
    n_neighbors = st.sidebar.slider("n_neighbors", 1, 15, 5)
elif model_name == "Gradient Boosting Classifier":
    n_estimators = st.sidebar.slider("n_estimators", 50, 300, 100)
    learning_rate = st.sidebar.slider("learning_rate", 0.01, 1.0, 0.1)

train_button = st.sidebar.button("Train Model")

# --- Help & Learn Section ---
with st.expander("📘 Help & Learn: Understand the App"):
    st.markdown("""
    ## 🔍 About This App
    This **Iris Flower Classifier** allows you to train and compare different machine learning models  
    for classifying iris flowers into three species: *Setosa*, *Versicolor*, and *Virginica*.  
    You can adjust hyperparameters, scale data, and view performance metrics.

    ---

    ## ⚙️ How It Works
    1. **Dataset:** Uses the famous Iris dataset with 150 samples and 4 features —  
       *sepal length*, *sepal width*, *petal length*, *petal width*.
    2. **Train-Test Split:** Divides data into training and testing sets.
    3. **Standardization:** If selected, features are scaled using `StandardScaler` for better model performance.
    4. **Model Training:** Choose an algorithm and tune its hyperparameters.
    5. **Evaluation:** Displays accuracy, confusion matrix, and classification report.

    ---

    ## 🧩 Models Available
    **1️⃣ Logistic Regression:**  
    - Linear model good for simple decision boundaries.  
    - *Hyperparameters:* `C` (inverse of regularization strength), `solver` (optimization algorithm).  

    **2️⃣ Random Forest Classifier:**  
    - Ensemble of decision trees; great for non-linear problems.  
    - *Hyperparameters:* `n_estimators` (number of trees), `max_depth` (depth of each tree).  

    **3️⃣ Gradient Boosting Classifier:**  
    - Builds trees sequentially to correct errors of previous ones.  
    - *Hyperparameters:* `n_estimators`, `learning_rate`.  

    **4️⃣ Support Vector Machine (SVM):**  
    - Finds a hyperplane that best separates classes.  
    - *Hyperparameters:* `C` (regularization), `kernel` (type of boundary: linear, RBF, etc.).  

    **5️⃣ K-Nearest Neighbors (KNN):**  
    - Classifies a point based on nearby samples.  
    - *Hyperparameters:* `n_neighbors` (number of nearby points to consider).

    ---

    ## 📊 Understanding the Output

    **✅ Accuracy:**  
    Shows the percentage of correctly predicted samples on test data.  
    (e.g., 0.97 → 97% accuracy).

    **📉 Confusion Matrix:**  
    Displays how many samples were correctly or incorrectly classified.  
    Diagonal = correct predictions.

    **📑 Classification Report:**  
    Shows `precision`, `recall`, and `f1-score` for each flower type.  
    - *Precision:* How many predicted positives were correct  
    - *Recall:* How many actual positives were detected  
    - *F1-score:* Balance between precision & recall

    ---

    ## 💾 Downloading Model
    After training, you can download the trained model as a `.pkl` file to reuse it for predictions later.

    ---

    ## 💡 Pro Tip
    Try changing models or parameters to see how accuracy changes —  
    this helps you understand how different algorithms behave on the same data.
    """)


#raw data display and eda

with st.expander("View Raw Data"):
    st.dataframe(pd.concat([X, y], axis=1).head(10))

#train and evaluate model
if train_button:
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

    # Scale if chosen
    if scale_data:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    else:
        X_train = X_train.values
        X_test = X_test.values

    # Choose model
    if model_name == "Logistic Regression":
        model = LogisticRegression(C=C, solver=solver, max_iter=200)
    elif model_name == "Random Forest Classifier":
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    elif model_name == "Support Vector Machine":
        model = SVC(C=C, kernel=kernel, probability=True)
    elif model_name == "K-Nearest Neighbors":
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
    elif model_name == "Gradient Boosting Classifier":
        model = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate, random_state=42)

    # Train
    model.fit(X_train, y_train)


    # Predict & metrics
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()

    st.subheader("Results")
    st.metric("Accuracy", f"{acc:.3f}")

    st.markdown("**Confusion Matrix**")
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax_cm)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)

    st.markdown("**Classification report**")
    st.dataframe(report_df.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}"}))

    # Allow download of model + scaler (if used)
    buf = io.BytesIO()
    # save scaler + model as a dict so app user can use same pipeline later
    artifact = {"model": model, "scaler": scaler if scale_data else None}
    joblib.dump(artifact, "iris_artifact.pkl")
    with open("iris_artifact.pkl", "rb") as f:
        data = f.read()
    st.download_button("Download trained model (pickle)", data, file_name="iris_artifact.pkl")

    st.success("Training and evaluation done! Try different models or hyperparameters.")
else:
    st.info("Choose model & hyperparameters from the sidebar, then click 'Train model' to start.")

#footer 
st.write("---")
st.markdown("""
<div style='text-align: center'>
    <h3>👨‍💻 Created by <a href='https://github.com/saurabh-srivastva' target='_blank'>Saurabh Srivastva</a></h3>
    <h4>📊 Data Analyst <h4>
    <p>
        <a href='https://github.com/saurabh-srivastva' target='_blank'>GitHub</a> |
        <a href='https://linkedin.com/in/saurabh-srivastva' target='_blank'>LinkedIn</a>
    </p>
</div>
""", unsafe_allow_html=True)