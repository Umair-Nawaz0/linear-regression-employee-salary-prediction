# Transcribed from linear_regression_employee_salary_prediction.pdf (cells [11]-[34]).
# Only adaptation: read_csv path changed from "/home/umair-nawaz/Downloads/expanded_employee_dataset_controlled_nulls.csv"
# to "data/expanded_employee_dataset_controlled_nulls.csv".
# Cell [24] is truncated at the PDF page margin after "Ci; the remainder
# ("City_Karachi","City_Peshawar","Department_IT"]]) was reconstructed from the
# columns shown in the [25] output in the PDF. No other code was added or changed.

# %% [11]
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# %% [12]
df = pd.read_csv("data/expanded_employee_dataset_controlled_nulls.csv")

# %% [13]
new_df = df.dropna()
new_df.reset_index(drop=True,inplace=True)

# %% [14]
df

# %% [15]
new_df

# %% [16]
le = LabelEncoder()
ohe = OneHotEncoder(sparse_output=False)

# %% [17]
new_df["encoded_Education_Level"] = le.fit_transform(new_df["Education_Level"])
new_df.drop("Education_Level",axis=1,inplace=True)

# %% [18]
encoded = ohe.fit_transform(new_df[["City"]])
encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out())
new_df = pd.concat([new_df,encoded_df],axis=1)
new_df.drop("City",axis=1,inplace=True)

# %% [19]
encoded2 = ohe.fit_transform(new_df[["Department"]])
encoded2_df = pd.DataFrame(encoded2, columns=ohe.get_feature_names_out())
new_df = pd.concat([new_df,encoded2_df],axis=1)
new_df.drop("Department",axis=1,inplace=True)

# %% [20]
new_df

# %% [21]
y = new_df["Salary"]
corr = new_df.corr()["Salary"].drop("Salary")
corr

# %% [22]
fig = px.imshow(
    corr.to_frame(),
    text_auto=True,
    color_continuous_scale="RdBu_r",
    aspect="auto",
    width=800,
    height=600,
    zmin=-0.1,
    zmax=0.1
)

# %% [23]
fig.show()

# %% [24]
final_df = new_df[["Age","Experience","Performance_Score","Certifications","encoded_Education_Level","City_Karachi","City_Peshawar","Department_IT"]]

# %% [25]
final_df

# %% [26]
x = final_df

# %% [27]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

# %% [28]
model = LinearRegression()
model.fit(x_train,y_train)

# %% [29]
y_predict=model.predict(x_test)

# %% [30]
mse = mean_squared_error(y_test,y_predict)
mse

# %% [31]
rmse = np.sqrt(mse)
print(rmse)

# %% [32]
r2 = r2_score(y_test,y_predict)
print(r2)

# %% [33]
x = list(range(len(y_test)))

# %% [34]
import plotly.graph_objects as go

fig = go.Figure()

# Actual values
fig.add_trace(go.Scatter(
    x=x,
    y=y_test,
    mode='markers',
    name='Actual',
))

# Predicted values
fig.add_trace(go.Scatter(
    x=x,
    y=y_predict,
    mode='lines',
    name='Predicted'
))

fig.update_layout(
    title='Actual vs Predicted',
    yaxis_title='Salary',
    xaxis_title='Age + Experience + Performance_Score + Certifications + Education_Level + City + Department',

     width=1600,
    height=600
)

fig.show()
