# Hands-On Demo: E-Commerce Data Journey (Detailed Step-by-Step Guide)

**Dataset**: `bigquery-public-data.thelook_ecommerce`

**Scenario**: We are data professionals at "The Look", an e-commerce apparel store. Our goal is to understand our sales performance, visualize revenue trends, and predict whether a shipped item is likely to be returned by the customer.

---

## Phase 0: Preparation (Do this before the demo)
Since you are presenting, make sure your environment is ready.
1. Go to the [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project or select an existing one. **Write down your Project ID.**
3. In the top search bar, type **BigQuery** and click on the BigQuery service.
4. On the left panel (Explorer pane), click the three dots next to your Project ID and select **Create dataset**.
5. Set the Dataset ID to `ecommerce_demo` and click **Create Dataset**.

---

## Phase 1: Exploratory Data Analysis (EDA) in Google Colab

**Objective**: Show how to connect to BigQuery from a Python notebook and create basic charts.

### Step 1: Open Google Colab
1. Open a new browser tab and go to [colab.research.google.com](https://colab.research.google.com/).
2. Click **New Notebook** at the bottom of the popup window.
3. Rename the notebook at the top left (e.g., to `E-Commerce EDA`).

### Step 2: Authenticate and Load Data
1. Copy the code below and paste it into the first empty cell.
2. **IMPORTANT**: Change `'YOUR_PROJECT_ID'` in the code to your actual Project ID.
3. Click the **Play button** on the left of the cell (or press Shift+Enter).
4. *Note: A popup will ask you to authenticate. Click "Allow" and sign in with your Google account.*

```python
# 1. Authenticate with Google Cloud
from google.colab import auth
auth.authenticate_user()

import pandas as pd
from google.cloud import bigquery
import matplotlib.pyplot as plt
import seaborn as sns

# REPLACE THIS WITH YOUR ACTUAL PROJECT ID
project_id = 'YOUR_PROJECT_ID' 
client = bigquery.Client(project=project_id)

# 2. Query Data from BigQuery Public Dataset
query = """
SELECT 
    oi.id as order_item_id,
    oi.status,
    oi.sale_price,
    p.category,
    p.department
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.products` p
ON oi.product_id = p.id
WHERE oi.created_at >= '2023-01-01'
LIMIT 100000
"""
# Download data into a Pandas DataFrame
df = client.query(query).to_dataframe()

# Create a new column to mark if an item was returned
df['is_returned'] = df['status'] == 'Returned'

print("Data successfully loaded! Here are the first 5 rows:")
print(df.head())
```

### Step 3: Visualize the Data
1. Click **+ Code** at the top to add a new cell.
2. Paste the following code and click **Play**. This will show a bar chart of Return Rates by Department.

```python
# Calculate return rate by department
return_rate = df.groupby('department')['is_returned'].mean().reset_index()

# Plot the chart
plt.figure(figsize=(8, 5))
sns.barplot(data=return_rate, x='department', y='is_returned')
plt.title('Return Rate by Department')
plt.ylabel('Return Rate (Percentage)')
plt.show()
```

---

## Phase 2: Data Warehousing & Visualization

**Objective**: Create a summary table in BigQuery and build a dashboard in Looker Studio.

### Step 1: Create a View in BigQuery
1. Go back to your [Google Cloud Console](https://console.cloud.google.com/) and open **BigQuery**.
2. Click the **+ (Compose new query)** button at the top to open a new query editor.
3. Paste the code below. **Change `YOUR_PROJECT_ID`** to your project ID.
4. Click the blue **RUN** button. This creates a saved view of your data for the dashboard.

```sql
CREATE OR REPLACE VIEW `YOUR_PROJECT_ID.ecommerce_demo.daily_sales_summary` AS
SELECT
  DATE(oi.created_at) AS sales_date,
  p.category,
  p.department,
  COUNT(DISTINCT oi.order_id) AS total_orders,
  SUM(oi.sale_price) AS total_revenue,
  COUNTIF(oi.status = 'Returned') AS returned_items,
  SAFE_DIVIDE(COUNTIF(oi.status = 'Returned'), COUNT(oi.id)) AS return_rate
FROM
  `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN
  `bigquery-public-data.thelook_ecommerce.products` p
ON
  oi.product_id = p.id
GROUP BY
  1, 2, 3;
```

### Step 2: Build the Looker Studio Dashboard
1. Open a new tab and go to [Looker Studio](https://lookerstudio.google.com/).
2. Click **Blank Report** (or Create -> Report).
3. A "Add data to report" window will appear. Select **BigQuery**.
4. Click **My Projects** -> Select your Project ID -> Select `ecommerce_demo` dataset -> Select `daily_sales_summary` table.
5. Click the blue **Add** button at the bottom right, then click **Add to Report**.
6. **Create a Time Series Chart**:
   - Click **Add a chart** on the top menu and select **Time series**. Click on the canvas to place it.
   - On the right panel, ensure **Dimension** is `sales_date` and **Metric** is `total_revenue`.
7. **Create a Scorecard (Total Revenue)**:
   - Click **Add a chart** -> **Scorecard**. Place it at the top.
   - Set **Metric** to `total_revenue`.

---

## Phase 3: Machine Learning (Vertex AI / BigQuery ML)

**Objective**: Show how easy it is to train a machine learning model using only SQL. BigQuery ML uses Vertex AI under the hood to process this.

### Step 1: Train the Model
1. Go back to **BigQuery**.
2. Click **+ (Compose new query)** to open a new editor.
3. Paste the code below (replace `YOUR_PROJECT_ID`).
4. Click **RUN**. *(Note: This usually takes 1-2 minutes to run because it's training a real Machine Learning model on Google's servers).*

```sql
CREATE OR REPLACE MODEL `YOUR_PROJECT_ID.ecommerce_demo.predict_return_model`
OPTIONS(model_type='LOGISTIC_REG', input_label_cols=['is_returned']) AS
SELECT
  IF(status = 'Returned', 1, 0) AS is_returned,
  sale_price,
  p.category,
  p.department,
  p.cost,
  u.country
FROM
  `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN
  `bigquery-public-data.thelook_ecommerce.products` p ON oi.product_id = p.id
JOIN
  `bigquery-public-data.thelook_ecommerce.users` u ON oi.user_id = u.id
WHERE
  oi.created_at < '2024-01-01'; 
```

### Step 2: Predict using the Model
1. Once the model is done training, click **+ (Compose new query)** again.
2. Paste the prediction code below and click **RUN**.
3. Show the results at the bottom: The `predicted_is_returned_probs` column now shows the AI's percentage guess of whether each item will be returned!

```sql
SELECT
  order_item_id,
  predicted_is_returned_probs
FROM
  ML.PREDICT(MODEL `YOUR_PROJECT_ID.ecommerce_demo.predict_return_model`,
    (
    SELECT
      oi.id AS order_item_id,
      sale_price,
      p.category,
      p.department,
      p.cost,
      u.country
    FROM
      `bigquery-public-data.thelook_ecommerce.order_items` oi
    JOIN
      `bigquery-public-data.thelook_ecommerce.products` p ON oi.product_id = p.id
    JOIN
      `bigquery-public-data.thelook_ecommerce.users` u ON oi.user_id = u.id
    WHERE
      oi.status = 'Processing' 
    LIMIT 100
    )
  );
```

### Step 3: Validate the Model (Extension)
1. Once the model is done training, click **+ (Compose new query)** again.
2. Paste the prediction code below and click **RUN**.
3. Show the results at the bottom: The model accuracy, recall, precision and others.

```sql
SELECT
*
FROM
ml.EVALUATE(MODEL `ecommerce_demo.predict_return_model`);
```