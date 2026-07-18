import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVC
# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Stock Market Prediction",
    page_icon="📈",
    layout="wide"
)

# ---------------- TITLE ---------------- #

st.title("📈 Stock Market Prediction using Machine Learning")

st.markdown("---")

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📂 Upload Dataset",
        "📊 Understand Dataset",
        "🧹 Data Cleaning",
        "📈 Exploratory Data Analysis",
        "⚙️ Feature Engineering",
        "✂️ Train Test Split",
        "🤖 Model Training",
        "💾 Save Model",
        "🔮 Prediction",
        "ℹ️ About"
    ]
)

# ---------------- SESSION ---------------- #

if "X_train" not in st.session_state:
    st.session_state.X_train = None

if "X_test" not in st.session_state:
    st.session_state.X_test = None

if "y_train" not in st.session_state:
    st.session_state.y_train = None

if "y_test" not in st.session_state:
    st.session_state.y_test = None
# ---------------- HOME ---------------- #

if page == "🏠 Home":

    st.header("Welcome")

    st.write("""
    ## Stock Market Prediction System

    This project performs:

    ✔ Upload Dataset

    ✔ Understand Dataset

    ✔ Data Cleaning

    ✔ Exploratory Data Analysis

    ✔ Feature Engineering

    ✔ Train Test Split

    ✔ Machine Learning Models

    ✔ Save Best Model

    ✔ Prediction
    """)

    st.info("Select a page from the left sidebar.")

# ---------------- UPLOAD DATASET ---------------- #

elif page == "📂 Upload Dataset":

    st.header("Upload CSV Dataset")

    file = st.file_uploader("Choose CSV File", type=["csv"])

    if file is not None:

        df = pd.read_csv(file)

        st.session_state.df = df

        st.success("Dataset Uploaded Successfully")

        st.dataframe(df)

# ---------------- UNDERSTAND DATASET ---------------- #

elif page == "📊 Understand Dataset":

    st.header("Understand Dataset")

    df = st.session_state.df

    if df is None:

        st.warning("Please upload dataset first.")

    else:

        option = st.selectbox(
            "Select",
            [
                "Shape",
                "Columns",
                "Information",
                "Describe",
                "Head",
                "Tail"
            ]
        )

        if option == "Shape":

            st.write(df.shape)

        elif option == "Columns":

            st.write(df.columns)

        elif option == "Information":

            info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str),
                "Missing Values": df.isnull().sum()
            })

            st.dataframe(info)

        elif option == "Describe":

            st.dataframe(df.describe())

        elif option == "Head":

            st.dataframe(df.head())

        elif option == "Tail":

            st.dataframe(df.tail())

# ---------------- DATA CLEANING ---------------- #

elif page == "🧹 Data Cleaning":

    st.header("Data Cleaning")

    df = st.session_state.df

    if df is None:

        st.warning("Upload dataset first.")

    else:

        st.subheader("Missing Values")

        st.write(df.isnull().sum())

        if st.button("Remove Missing Values"):

            df = df.dropna()

            st.session_state.df = df

            st.success("Missing Values Removed")

            st.dataframe(df)

        st.subheader("Duplicate Values")

        st.write("Duplicates :", df.duplicated().sum())

        if st.button("Remove Duplicates"):

            df = df.drop_duplicates()

            st.session_state.df = df

            st.success("Duplicate Rows Removed")

            st.dataframe(df)

        st.subheader("Data Types")

        st.write(df.dtypes)

# ---------------- EDA ---------------- #
# ---------------- EDA ---------------- #

elif page == "📈 Exploratory Data Analysis":

    st.header("📈 Exploratory Data Analysis")

    df = st.session_state.df

    if df is None:

        st.warning("Please upload a dataset first.")

    else:

        st.subheader("Dataset Preview")
        st.dataframe(df)

        st.markdown("---")

        option = st.selectbox(
            "Choose Visualization",
            (
                "Correlation Heatmap",
                "Histogram",
                "Box Plot",
                "Scatter Plot",
                "Line Chart",
                "Bar Chart",
                "Pie Chart"
            )
        )

        # ---------------- Heatmap ---------------- #

        if option == "Correlation Heatmap":

            numeric_df = df.select_dtypes(include=np.number)

            if numeric_df.shape[1] < 2:
                st.warning("Need at least two numeric columns.")
            else:
                fig, ax = plt.subplots(figsize=(10,8))
                sns.heatmap(
                    numeric_df.corr(),
                    annot=True,
                    cmap="coolwarm",
                    ax=ax
                )
                st.pyplot(fig)

        # ---------------- Histogram ---------------- #

        elif option == "Histogram":

            numeric = df.select_dtypes(include=np.number).columns

            col = st.selectbox("Select Column", numeric)

            fig, ax = plt.subplots()

            ax.hist(df[col], bins=20)

            ax.set_title(col)

            st.pyplot(fig)

        # ---------------- Box Plot ---------------- #

        elif option == "Box Plot":

            numeric = df.select_dtypes(include=np.number).columns

            col = st.selectbox("Select Column", numeric)

            fig, ax = plt.subplots(figsize=(7,5))

            sns.boxplot(y=df[col], ax=ax)

            st.pyplot(fig)

        # ---------------- Scatter Plot ---------------- #

        elif option == "Scatter Plot":

            numeric = df.select_dtypes(include=np.number).columns

            x = st.selectbox("X-axis", numeric)

            y = st.selectbox("Y-axis", numeric)

            fig, ax = plt.subplots()

            ax.scatter(df[x], df[y])

            ax.set_xlabel(x)

            ax.set_ylabel(y)

            st.pyplot(fig)

        # ---------------- Line Chart ---------------- #

        elif option == "Line Chart":

            numeric = df.select_dtypes(include=np.number).columns

            col = st.selectbox("Select Column", numeric)

            st.line_chart(df[col])

        # ---------------- Bar Chart ---------------- #

        elif option == "Bar Chart":

            numeric = df.select_dtypes(include=np.number).columns

            col = st.selectbox("Select Column", numeric)

            st.bar_chart(df[col])

        # ---------------- Pie Chart ---------------- #

        elif option == "Pie Chart":

            categorical = df.select_dtypes(include="object").columns

            if len(categorical) == 0:

                st.warning("No categorical column found.")

            else:

                col = st.selectbox("Select Category", categorical)

                counts = df[col].value_counts()

                fig, ax = plt.subplots()

                ax.pie(
                    counts,
                    labels=counts.index,
                    autopct="%1.1f%%"
                )

                ax.set_title(col)

                st.pyplot(fig)

# ---------------- FEATURE ENGINEERING ---------------- #
# ---------------- FEATURE ENGINEERING ---------------- #

elif page == "⚙️ Feature Engineering":

    st.header("⚙️ Feature Engineering")

    df = st.session_state.df

    if df is None:

        st.warning("Upload dataset first.")

    else:

        st.subheader("Dataset")

        st.dataframe(df.head())

        st.markdown("---")

        st.subheader("Categorical Columns")

        cat_cols = df.select_dtypes(include="object").columns

        if len(cat_cols) == 0:

            st.success("No categorical columns found.")

        else:

            st.write(cat_cols)

            selected = st.selectbox(
                "Select Column",
                cat_cols
            )

            if st.button("Apply Label Encoding"):

                from sklearn.preprocessing import LabelEncoder

                le = LabelEncoder()

                df[selected] = le.fit_transform(df[selected].astype(str))

                st.session_state.df = df

                st.success("Label Encoding Applied Successfully")

                st.dataframe(df.head())

        st.markdown("---")

        st.subheader("Feature Selection")

        columns = df.columns.tolist()

        target = st.selectbox(
            "Select Target Column",
            columns,
            key="target_column"
        )

        features = st.multiselect(
            "Select Feature Columns",
            [c for c in columns if c != target],
            default=[c for c in columns if c != target]
        )

        if len(features) > 0:

            X = df[features]

            y = df[target]

            st.write("Feature Shape :", X.shape)

            st.write("Target Shape :", y.shape)

            st.dataframe(X.head())

            st.dataframe(y.head())


# ---------------- TRAIN TEST ---------------- #
# ---------------- TRAIN TEST SPLIT ---------------- #

elif page == "✂️ Train Test Split":

    st.header("✂️ Train Test Split")

    df = st.session_state.df

    if df is None:

        st.warning("Please upload a dataset first.")

    else:

        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder
        from pandas.api.types import is_numeric_dtype

        target = "Market_Cap"

        X = df[
            [
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "PE_Ratio",
                "Dividend_Yield",
                "Volatility",
                "Sentiment_Score"
            ]
        ]

        y = df[target]

        # Convert Date columns if present
        for col in X.columns:
            if "date" in col.lower():
                X[col] = pd.to_datetime(X[col])
                X[col] = X[col].astype("int64") // 10**9

        X = pd.get_dummies(X)

        if not is_numeric_dtype(y):

            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))

            st.success("Target Column Encoded")

        test_size = st.slider(
            "Test Size (%)",
            10,
            50,
            20
        )

        random_state = st.number_input(
            "Random State",
            value=42
        )

        if st.button("Split Dataset"):

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size / 100,
                random_state=random_state
            )

            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test

            st.success("Dataset Split Successfully!")

            col1, col2 = st.columns(2)

            with col1:
                st.write("### X Train Shape")
                st.write(X_train.shape)

                st.write("### X Test Shape")
                st.write(X_test.shape)

            with col2:
                st.write("### y Train Shape")
                st.write(y_train.shape)

                st.write("### y Test Shape")
                st.write(y_test.shape)

            st.subheader("X Train")
            st.dataframe(X_train.head())

            st.subheader("X Test")
            st.dataframe(X_test.head())

            st.subheader("y Train")
            st.write(y_train[:5])

            st.subheader("y Test")
            st.write(y_test[:5])


# ---------------- MODEL TRAINING ---------------- #
# ---------------- MODEL TRAINING ---------------- #
elif page == "🤖 Model Training":

    st.header("🤖 Model Training")

    if st.session_state.X_train is None:

        st.warning("Please perform Train Test Split first.")

    else:

        import pandas as pd
        import joblib

        from pandas.api.types import is_numeric_dtype

        X_train = st.session_state.X_train
        X_test = st.session_state.X_test
        y_train = st.session_state.y_train
        y_test = st.session_state.y_test

        if st.button("Train Models"):

            from sklearn.linear_model import LinearRegression
            from sklearn.tree import DecisionTreeRegressor
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.neighbors import KNeighborsRegressor

            from sklearn.metrics import (
                mean_absolute_error,
                mean_squared_error,
                r2_score
            )

            models = {

                "Linear Regression": LinearRegression(),

                "Decision Tree": DecisionTreeRegressor(random_state=42),

                "Random Forest": RandomForestRegressor(random_state=42),

                "KNN": KNeighborsRegressor()

            }

            results = []

            best_model = None
            best_score = -999999

            for name, model in models.items():

                model.fit(X_train, y_train)

                pred = model.predict(X_test)

                mae = mean_absolute_error(y_test, pred)

                mse = mean_squared_error(y_test, pred)

                rmse = mse ** 0.5

                r2 = r2_score(y_test, pred)

                results.append([
                    name,
                    round(mae, 4),
                    round(mse, 4),
                    round(rmse, 4),
                    round(r2, 4)
                ])

                if r2 > best_score:

                    best_score = r2
                    best_model = model

            result_df = pd.DataFrame(
                results,
                columns=[
                    "Model",
                    "MAE",
                    "MSE",
                    "RMSE",
                    "R2 Score"
                ]
            )

            st.subheader("Model Comparison")
            st.dataframe(result_df)

            best_model_name = result_df.loc[
                result_df["R2 Score"].idxmax()
            ]["Model"]

            st.success(f"🏆 Best Model: {best_model_name}")

            # Save Model
            joblib.dump(best_model, "best_model.pkl")

            st.session_state.best_model = best_model
            st.session_state.result_df = result_df

            st.success("✅ Best Model Saved Successfully!")

# ---------------- SAVE MODEL ---------------- #

# ---------------- SAVE MODEL ---------------- #

elif page == "💾 Save Model":

    st.header("💾 Save Best Model")

    if st.session_state.best_model is None:

        st.warning("Please train the models first.")

    else:

        if st.button("Save Best Model"):

            joblib.dump(st.session_state.best_model, "best_model.pkl")

            st.success("✅ Model Saved Successfully!")

            st.write("Model Name: best_model.pkl")

            st.balloons()

        st.markdown("---")

        st.write("The trained model has been saved in your project folder.")

        st.code("best_model.pkl")
# ---------------- PREDICTION ---------------- #
elif page == "🔮 Prediction":

    st.header("🔮 Prediction")

    import joblib
    import pandas as pd
    import os

    if not os.path.exists("best_model.pkl"):

        st.error("Please train and save the model first.")

    else:

        model = joblib.load("best_model.pkl")

        # Input Fields
        open_price = st.number_input("Open Price", value=100.0)
        high_price = st.number_input("High Price", value=110.0)
        low_price = st.number_input("Low Price", value=95.0)
        close_price = st.number_input("Close Price", value=105.0)
        volume = st.number_input("Volume", value=100000)
        pe_ratio = st.number_input("PE Ratio", value=20.0)
        dividend_yield = st.number_input("Dividend Yield", value=2.5)
        volatility = st.number_input("Volatility", value=1.8)
        sentiment_score = st.number_input("Sentiment Score", value=0.7)


        if st.button("Predict"):

            input_data = pd.DataFrame({
                "Open": [open_price],
                "High": [high_price],
                "Low": [low_price],
                "Close": [close_price],
                "Volume": [volume],
                "PE_Ratio": [pe_ratio],
                "Dividend_Yield": [dividend_yield],
                "Volatility": [volatility],
                "Sentiment_Score": [sentiment_score]
            })


            st.write("Input Data")

            st.dataframe(input_data)


            prediction = model.predict(input_data)

            st.write("Raw Prediction:", prediction)

            st.success(
                f"Predicted Market Cap: {prediction[0]}"
            )
            
# ---------------- ABOUT ----------------
elif page == "📈 Stock Price Prediction":

    st.header("Stock Prediction")

    st.write("""
    Enter stock details
    """)


elif page == "ℹ️ About":

    st.header("About Project")

    st.write("""
    ## 📈 Stock Market Prediction using Machine Learning

    ### Developed Using:

    • Python  
    • Streamlit  
    • Pandas  
    • NumPy  
    • Scikit-learn  
    • Matplotlib  
    • Seaborn
    """)
#=======================
