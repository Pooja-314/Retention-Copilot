# 📡 Retention Copilot — Multimodal Customer Churn Intelligence System

Retention Copilot is an end-to-end **AI-powered customer retention intelligence platform** built for the telecom domain. It combines **structured customer account data** with **unstructured customer feedback signals** to predict churn risk, analyze dissatisfaction patterns, and recommend retention actions.

Unlike a basic churn prediction dashboard, this project is designed as a **multimodal retention intelligence system** that brings together:

- **Machine Learning** for churn risk prediction  
- **Deep Learning + NLP** for customer feedback intelligence  
- **Explainable AI (SHAP)** for model transparency  
- **Business dashboards** for churn, revenue, and retention insights  
- **Batch scoring workflows** for multi-customer decision support  

The system is built to simulate how a **CRM retention analytics platform** could work inside a real telecom business environment — helping teams identify **which customers are likely to churn, why they may leave, and what action should be taken next**.

---

## 🚀 What this project does

Retention Copilot supports multiple decision-making layers inside a customer retention workflow:

- **Single Customer Risk Review**  
  Predict churn probability for an individual customer using account, billing, and usage attributes, along with optional feedback text.

- **Feedback Intelligence Analysis**  
  Detect customer sentiment from feedback and identify likely complaint themes such as billing issues or service quality concerns.

- **Batch Prediction for Multiple Customers**  
  Upload a CSV file containing customer records and generate churn predictions, sentiment labels, complaint themes, risk levels, and retention actions at scale.

- **Business Dashboard for Retention Insights**  
  Analyze customer risk distribution, churn segments, complaint trends, revenue-at-risk patterns, and recommended business actions.

- **Model Explainability with SHAP**  
  Understand which features influenced churn predictions and improve trust in model decisions.

---

## 🎯 Core Objective

The objective of Retention Copilot is not just to classify churn, but to turn churn prediction into a **business decision-support system** by answering three practical questions:

1. **Who is at risk of churning?**  
2. **Why might they leave?**  
3. **What should the business do next to retain them?**

## 📌 Problem Statement

Customer churn is one of the most expensive challenges for subscription-based businesses, especially in the **telecom industry**, where customers can switch providers due to pricing issues, poor service quality, billing confusion, or weak support experiences.

Traditional churn models usually answer only one question:

> **Will this customer churn or not?**

That is useful, but it is not enough for business teams who need to make real retention decisions.

A practical retention system should also help answer:

- **Why is the customer dissatisfied?**
- **What complaint pattern is visible in their feedback?**
- **Which customers should be prioritized first?**
- **What retention action should the business take?**

Retention Copilot was built to address this gap by combining **predictive modeling** with **feedback intelligence** and **business-facing decision support**.

---

## 💡 Why this project matters

In real-world telecom businesses, churn is rarely caused by a single factor. A customer may leave because of a combination of:

- high monthly charges
- month-to-month contract behavior
- short tenure / low loyalty
- billing problems
- poor service quality
- unresolved support experiences
- negative customer sentiment in feedback

This means churn is both a **structured data problem** and an **unstructured feedback problem**.

That is why this project follows a **multimodal approach**:

- **Structured customer/account data** is used for churn prediction
- **Customer feedback text** is used for sentiment and complaint analysis
- **Retention logic** is applied to convert predictions into business actions

---

## 🧠 Project Vision

The goal of Retention Copilot is to simulate an **AI-powered customer retention copilot** that could support telecom CRM, customer success, or revenue teams.

Instead of stopping at a churn score, the system is designed to produce a richer retention workflow:

### It identifies:
- customers likely to churn
- their churn probability and risk level
- the sentiment of their feedback
- possible complaint themes behind dissatisfaction

### It then supports action by:
- surfacing high-risk customers
- suggesting retention actions
- enabling batch scoring for multiple customers
- showing business dashboards for revenue and churn insights
- providing explainability through SHAP

---

## 🔍 What makes this different from a basic churn dashboard?

Many churn projects stop at:
- training one ML model
- showing churn yes/no
- plotting a few charts

Retention Copilot goes further by framing churn as a **retention intelligence workflow**.

### This project combines:
- **ML-based churn prediction**
- **DL/NLP-based feedback analysis**
- **complaint theme detection**
- **risk segmentation**
- **retention action recommendations**
- **batch prediction pipelines**
- **business dashboard reporting**
- **model explainability**

So the project is positioned not just as a prediction model, but as a **decision-support system for customer retention**.

## ✨ Key Features

Retention Copilot is designed as a **multimodal customer retention intelligence platform** rather than a simple churn classifier. It brings together churn prediction, feedback analysis, explainability, and business dashboards in one workflow.

### 🔍 1) Single Customer Churn Prediction
Analyze one customer at a time using structured customer/account information such as:

- tenure
- monthly charges
- total charges
- contract type
- payment method
- internet service
- customer value / new customer indicators

The app returns:

- **Churn label** → *Likely to Churn / Safe Customer*
- **Churn probability**
- **Risk level**
- **Feedback intelligence signal**
- **Complaint theme**
- **Suggested retention action**

---

### 💬 2) Feedback Intelligence Analysis
Retention Copilot supports optional **customer feedback text** as an additional signal.

If feedback is provided, the system performs:

- **sentiment classification**
- **complaint theme detection**
- **feedback-driven retention insight generation**

This allows the app to move beyond churn probability and provide a more practical explanation of **why a customer may be dissatisfied**.

Example complaint themes include:
- Billing Issue
- Service Quality Issue
- Support Experience Concern
- General Feedback

---

### 📂 3) Batch Prediction for Multiple Customers
The app supports **CSV-based batch scoring** for multiple customer records at once.

Users can upload a dataset and generate predictions for an entire customer list, including:

- churn label
- churn probability
- risk level
- sentiment label
- complaint theme
- retention action

This makes the system useful for **CRM teams, analysts, and retention managers** who need to prioritize multiple customers at scale.

---

### 📊 4) Business Dashboard for Retention Insights
Retention Copilot includes a **business dashboard layer** that transforms predictions into decision-support insights.

The dashboard helps analyze:

- churn distribution
- high-risk customers
- average churn probability
- top complaint themes
- revenue-at-risk patterns
- retention action trends
- customer segmentation insights

This section is designed to simulate how retention analytics could be presented to **business stakeholders** rather than only technical users.

---

### 🧠 5) Explainability with SHAP
To improve trust and transparency, the churn model is supported by **SHAP-based explainability**.

This helps answer questions such as:

- Which features contributed most to a churn prediction?
- Was the prediction driven by billing, tenure, charges, or contract type?
- What pushed a customer toward high risk?

This makes the system more useful for both **analysts** and **interview/project demonstrations**.

---

### 📁 6) Prediction History & Insights Tracking
The application includes a history layer for prediction outputs, making it easier to:

- review previous prediction runs
- inspect batch outputs
- revisit churn insights
- track retention intelligence results over time

This makes the project feel more like a working product rather than a one-time model demo.

---

### 🧭 7) Role-Oriented App Experience
The interface is structured around different usage contexts such as:

- **Single-customer review**
- **Batch scoring**
- **Business dashboard analysis**
- **Model explainability**
- **History and reporting**

This creates a more realistic analytics workflow for users such as:
- CRM / retention managers
- data analysts
- data science learners
- portfolio reviewers / interviewers

---

### 📄 8) Exportable Outputs and Business Reporting
The platform supports export workflows such as:

- downloading scored batch prediction results
- reviewing summarized retention insights
- generating business-facing report outputs

This improves the project’s usefulness as a **portfolio-grade analytics application** rather than just a notebook experiment.

## 🛠 Tech Stack

Retention Copilot combines **machine learning, deep learning, NLP, explainability, and dashboard engineering** into one end-to-end retention intelligence workflow.

### **Programming Language**
- **Python** — core language used for data processing, modeling, dashboard logic, and reporting

---

### **Frontend / App Layer**
- **Streamlit** — interactive web application interface
- **streamlit-option-menu** — sidebar navigation and role-based app flow

---

### **Machine Learning for Churn Prediction**
- **XGBoost** — primary churn prediction model
- **scikit-learn** — preprocessing, feature handling, scaling, evaluation utilities, and supporting ML workflows

Used for:
- churn probability prediction
- risk classification
- structured customer scoring
- batch prediction pipelines

---

### **Deep Learning + NLP for Feedback Intelligence**
- **TensorFlow / Keras** — deep learning model for customer feedback sentiment classification
- **TF-IDF Vectorization** — text feature extraction for customer feedback
- **NLTK**
- **VADER Sentiment** — lexical sentiment signals used during feature engineering / feedback processing

Used for:
- customer feedback sentiment analysis
- feedback signal extraction
- complaint intelligence support

---

### **Explainability**
- **SHAP** — model explainability for churn predictions

Used for:
- feature importance visualization
- local prediction explanation
- improving interpretability of churn decisions

---

### **Data Analysis & Visualization**
- **pandas** — tabular data handling and transformation
- **NumPy** — numerical operations
- **Matplotlib** — business charts and retention visualizations
- **Seaborn** — additional plotting support for analysis workflows

Used for:
- dashboard charts
- churn summaries
- retention insight visualizations
- model evaluation plots

---

### **Storage / Persistence**
- **SQLite** — lightweight storage for prediction history, insights tracking, and app-level persistence

Used for:
- storing prediction outputs
- retaining historical scoring records
- supporting insights/history workflows inside the app

---

### **Reporting / File Handling**
- **ReportLab** — PDF business report generation
- **openpyxl** — spreadsheet handling support
- **Pillow** — image handling support where required

---

## ⚙️ Stack Summary

| Layer | Tools / Libraries |
|------|-------------------|
| **App UI** | Streamlit, streamlit-option-menu |
| **Churn Prediction** | XGBoost, scikit-learn |
| **Feedback Intelligence** | TensorFlow, Keras, TF-IDF, NLTK, VADER |
| **Explainability** | SHAP |
| **Data Handling** | pandas, NumPy, SciPy |
| **Visualization** | Matplotlib, Seaborn |
| **Storage** | SQLite |
| **Reporting** | ReportLab, openpyxl |

---

## 🧠 Why this stack was chosen

This stack was selected to keep the project both **practical** and **portfolio-relevant**:

- **XGBoost** provides strong performance for structured churn prediction
- **TF-IDF + Deep Learning** allows the system to use customer feedback as an additional signal
- **SHAP** improves trust and interpretability of churn predictions
- **Streamlit** makes it possible to turn the ML pipeline into a usable business-facing application
- **SQLite + reporting workflows** make the project feel closer to a deployable analytics product rather than a notebook-only prototype


## ⚙️ System Workflow / Architecture

Retention Copilot is built as a **multimodal customer retention intelligence workflow** that combines structured customer data, optional feedback text, machine learning predictions, deep learning-based feedback analysis, and business-facing retention outputs.

At a high level, the system follows the pipeline below:

```text
Customer Data / CSV Input
        │
        ├── Structured Customer Features
        │       ├── preprocessing
        │       ├── feature engineering
        │       ├── scaling / transformation
        │       └── churn prediction using XGBoost
        │
        ├── Optional Customer Feedback
        │       ├── text cleaning / TF-IDF transformation
        │       ├── deep learning sentiment prediction
        │       └── complaint theme detection
        │
        └── Retention Intelligence Layer
                ├── churn probability + churn label
                ├── risk level assignment
                ├── sentiment / feedback signal
                ├── complaint theme
                ├── retention action recommendation
                └── dashboard / SHAP / history / reporting outputs


## 🧭 Application Pages / Module Overview

Retention Copilot is designed as an **interactive retention intelligence application** with multiple modules, each focused on a different part of the churn analysis workflow.

The app is organized into the following pages:

---

## 🔍 1) Single Prediction — Customer Risk Review

This page is designed for **customer-level churn analysis**.  
It allows a user to manually enter customer details and evaluate churn risk for a single customer in real time.

### Typical input fields include:
- customer ID
- tenure
- monthly charges
- total charges
- contract type
- payment method
- internet service
- senior citizen / partner / dependents flags
- optional customer feedback text

### Output generated on this page:
- **Churn prediction label**
- **Churn probability**
- **Risk level**
- **Feedback sentiment**
- **Complaint theme**
- **Retention action recommendation**

### Purpose
This page simulates how a **CRM manager, analyst, or support team** might review an individual customer case before deciding on a retention intervention.

---

## 💬 2) Feedback Intelligence Layer inside Single Prediction

When feedback text is provided for a customer, Retention Copilot runs an additional **feedback intelligence analysis** pipeline.

This layer helps identify:
- whether the feedback is **positive, neutral, or negative**
- what type of issue may be present in the feedback
- whether the customer is showing signs of dissatisfaction that support churn risk

### Example business signals extracted:
- billing issue
- service quality concern
- general dissatisfaction
- support-related complaint

### Why this matters
A churn score alone does not explain *why* a customer may leave.  
This feedback layer makes the project more practical by adding a **text-based dissatisfaction signal** to the decision workflow.

---

## 📂 3) Batch Prediction — Multi-Customer Scoring

This page supports **CSV upload-based churn scoring** for multiple customers at once.

Instead of reviewing one customer manually, a user can upload a structured dataset and run predictions across a larger customer group.

### Batch output includes:
- **Churn_Label**
- **Churn_Probability**
- **Risk_Level**
- **Sentiment_Label** *(when feedback is available)*
- **Complaint_Theme**
- **Retention_Action**

### Business use case
This page is useful for:
- CRM teams prioritizing high-risk customers
- analysts reviewing churn patterns across a customer base
- retention campaign planning
- customer success teams preparing intervention lists

### Additional utility
The scored output can be previewed inside the app and downloaded for further analysis.

---

## 📊 4) Business Dashboard — Retention Insights Layer

The Business Dashboard translates raw predictions into **business-facing insights**.

Rather than focusing on one customer at a time, this page helps analyze the broader retention picture across a dataset.

### Dashboard insights may include:
- total customers scored
- number of high-risk customers
- average churn probability
- top complaint themes
- churn distribution patterns
- risk segmentation
- retention action distribution
- customer value / revenue-related insights

### Purpose
This page is intended to simulate the kind of dashboard a **business manager, retention lead, or analyst** might use to understand where churn risk is concentrated and what action patterns are emerging.

---

## 🧠 5) Explainability — SHAP Interpretation

The Explainability page helps interpret the churn model using **SHAP-based feature impact analysis**.

It answers questions such as:
- Which features pushed a prediction toward churn?
- Which features reduced churn risk?
- How important were tenure, charges, contract type, or billing behavior?

### Why this page matters
This adds a layer of **transparency and interpretability** to the project, which is useful for:
- data science demonstrations
- stakeholder trust
- model debugging / analysis
- interview explanations of feature impact

---

## 📁 6) Insights & History Center

The Insights & History Center acts as a lightweight **tracking and review layer** for previously generated outputs.

This module can be used to:
- revisit prediction results
- review earlier scoring runs
- inspect batch outputs
- analyze previously generated retention insights

### Purpose
This makes the application feel more like a working analytics product rather than a one-time prediction demo.

---

## ℹ 7) Help & Info

The Help & Info page provides an overview of the project and explains:

- the business problem being solved
- the purpose of each module
- the technology stack
- the modeling approach
- the project’s retention intelligence workflow

This page is especially useful for:
- project reviewers
- recruiters
- interviewers
- users exploring the app for the first time

---

## 👥 Intended User Personas

Retention Copilot is designed to be understandable across both **technical** and **business** use cases.

### The app can be viewed from multiple perspectives:

#### **For CRM / Retention Teams**
- identify high-risk customers
- review dissatisfaction signals
- prioritize intervention actions

#### **For Analysts / Data Science Learners**
- explore churn scoring workflows
- study feedback intelligence integration
- review model explainability and retention segmentation

#### **For Recruiters / Interviewers**
- evaluate the project as a complete AI/ML portfolio system that combines:
  - predictive modeling
  - NLP / sentiment analysis
  - explainability
  - dashboard analytics
  - business-facing decision support                

  ## 📸 Application Walkthrough

Below are some key views from **Retention Copilot** showing how churn prediction, feedback intelligence, and retention analytics are surfaced through the application.

---

### 🏠 1) Application Home / Entry View

This is the landing view of Retention Copilot and introduces the platform as a **multimodal customer churn intelligence system**.  
It acts as the entry point into the app and frames the project as a business-facing retention intelligence product.

![Retention Copilot Home](assets/cover_page.png)

---

### 🔍 2) Single Customer Risk Review

The **Single Prediction** page is designed for customer-level churn analysis.  
A user can manually enter structured customer information, optionally provide customer feedback, and receive:

- churn prediction label
- churn probability
- risk level
- feedback sentiment
- complaint theme
- retention action recommendation

This page demonstrates how structured churn prediction and feedback intelligence are combined for a single customer case.

![Single Prediction](assets/single_prediction_page.png)

---

### 📂 3) Batch Prediction for Multiple Customers

The **Batch Prediction** page supports CSV-based scoring for multiple customers at once.  
It is designed for analyst or CRM-style workflows where churn predictions need to be generated at scale.

Typical output includes:
- churn label
- churn probability
- risk level
- sentiment label
- complaint theme
- retention action

This makes the project useful for prioritizing high-risk customers across a larger customer base.

![Batch Prediction](assets/batch_prediction_page.png)

---

### 📊 4) Business Dashboard — Retention Insights

The **Business Dashboard** converts model outputs into business-facing retention insights.

It helps summarize:
- high-risk customers
- churn distribution
- average churn probability
- complaint theme patterns
- retention action trends
- business-level retention signals

This page is designed to simulate how churn intelligence could be surfaced to retention teams, CRM stakeholders, or business analysts.

![Business Dashboard](assets/business_dashboard_page.png)

---

### ℹ 5) Help & Info / Project Guide

The **Help & Info** page explains the project from both a business and technical perspective, including:
- the churn problem being addressed
- the purpose of each app module
- the modeling workflow
- the technology stack
- the retention intelligence objective of the system

This page is especially useful for portfolio review, recruiter walkthroughs, and project demos.

![Help & Info](assets/help_info_page.png)

---

### 🧠 6) Explainability with SHAP *(Optional)*

The **Explainability** page provides SHAP-based model interpretation to show which features influenced churn predictions.  
This helps make the model more transparent and easier to interpret from an analytics perspective.

![Explainability](assets/shap_page.png)

---

### 📁 7) Insights & History Center *(Optional)*

The **Insights & History Center** provides a lightweight review layer for previous prediction outputs, allowing users to revisit churn scoring results and inspect earlier retention insights.

![Insights & History](assets/history_insights_page.png)

## 📁 Project Structure

The repository is organized to separate the **application layer**, **model assets**, **data files**, **source modules**, and **supporting outputs** used across the retention intelligence workflow.

```bash
Retention-Copilot/
│
├── app.py                          # Main Streamlit application
├── config.py                       # App-level configuration / constants
├── utils.py                        # Shared utility functions used across the app
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── LICENSE                        # Open-source license
├── .gitignore                     # Files/folders excluded from Git tracking
│
├── assets/                        # Screenshots used in README / project demo
│   ├── cover_page.png
│   ├── single_prediction_page.png
│   ├── batch_prediction_page.png
│   ├── business_dashboard_page.png
│   ├── help_info_page.png
│   ├── shap_page.png              # optional
│   └── history_insights_page.png  # optional
│
├── data/
│   ├── featured/                  # Demo / featured dataset(s) used in the app
│   ├── templates/                 # CSV templates for batch prediction & dashboard input
│   └── raw/                       # Raw reference datasets (optional)
│
├── models/                        # Saved ML / DL model artifacts
│   ├── best_ml_model.pkl
│   ├── best_dl_model.h5
│   ├── scaler.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── label_encoders.pkl
│   └── tfidf_features.json
│
├── outputs/                       # Generated outputs, reports, DB history, evaluation visuals
│   ├── business_summary_report.pdf
│   ├── prediction_history.db
│   ├── models_evaluation/
│   └── models_visuals/
│
├── reports/                       # Project reports / supporting documentation
│
└── src/                           # Core source modules for preprocessing, features, training, and prediction
    ├── __init__.py
    ├── data_preprocessing.py
    ├── feature_engineering.py
    ├── model_preparation.py
    ├── model_training_evaluation.py
    └── telco_churn_with_feedback_prediction.py

## ⚙️ Installation & Setup

Follow the steps below to run **Retention Copilot** locally.

### **Step 1: Clone the Repository**
```bash
git clone https://github.com/Pooja-314/Retention-Copilot.git
cd Retention-Copilot
```

> If your final repository name is different, update the GitHub URL accordingly.

### **Step 2: Create and Activate a Virtual Environment**

Using a virtual environment is recommended so the project dependencies stay isolated.

#### **Windows (PowerShell)**
```bash
python -m venv .venv
.venv\Scripts\activate
```

#### **Windows (Command Prompt)**
```bash
python -m venv .venv
.venv\Scripts\activate.bat
```

#### **macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### **Step 3: Install Dependencies**
Once the virtual environment is activated, install all required packages:

```bash
pip install -r requirements.txt
```

### **Step 4: Verify Required Project Files**
Before running the app, make sure the following project files are present.

#### **Inside `models/`**
- `best_ml_model.pkl`
- `best_dl_model.h5`
- `scaler.pkl`
- `tfidf_vectorizer.pkl`
- `label_encoders.pkl`
- `tfidf_features.json`

#### **Inside `data/`**
- featured sample dataset(s)
- batch prediction template CSV
- business dashboard template CSV

These files are required for churn prediction, feedback intelligence, and dashboard workflows.

### **Step 5: Run the Streamlit App**
After installation, launch the app using:

```bash
streamlit run app.py
```

Once the app starts, Streamlit will open a local browser URL such as:

```bash
http://localhost:8501
```

### **Step 6: Recommended Python Version**
For best compatibility with the ML / DL stack used in this project, use:

- **Python 3.11 (64-bit)**

### **Step 7: Explore the Application**
A simple way to test the app locally is:

1. Open the **Single Prediction** page and test one customer scenario  
2. Upload a sample CSV in **Batch Prediction** to generate multi-customer churn insights  
3. Open the **Business Dashboard** to view retention summaries and risk patterns  
4. Use the **Explainability** page to inspect churn drivers  
5. Check the **Help & Info** page for project guidance and context  

## 🛠 Troubleshooting

### **If `pip install -r requirements.txt` fails**
Make sure:
- you are using **Python 3.11 (64-bit)**
- your virtual environment is activated
- you are inside the project root folder

You can also upgrade pip first:

```bash
python -m pip install --upgrade pip
```

### **If TensorFlow / NumPy installation fails**
- verify that the virtual environment is using the correct Python version
- avoid mixing multiple Python installations in the same environment

### **If Streamlit does not launch**
Run the following from the project root folder:

```bash
streamlit run app.py
```

## ▶️ How to Use the Application

Retention Copilot can be used in multiple ways depending on whether you want to analyze a **single customer**, score **multiple customers in batch**, review **business retention insights**, or inspect **model explainability**.

---

### **1) Single Prediction — Customer Risk Review**

Use the **Single Prediction** page when you want to analyze churn risk for **one customer at a time**.

#### **How to use**
1. Open the **Single Prediction** page from the sidebar.
2. Fill in the structured customer details such as:
   - Customer ID
   - Tenure
   - Monthly Charges
   - Total Charges
   - Contract Type
   - Payment Method
   - Internet Service
   - Customer flags such as senior citizen / partner / dependents / new customer / high-value customer
3. (Optional) Add a **customer feedback text** entry.
4. Click the prediction button to run the analysis.

#### **What the page returns**
- **Churn Prediction** → whether the customer is likely to churn
- **Churn Probability** → predicted churn risk score
- **Risk Level** → low / medium / high risk categorization
- **Feedback Signal** → sentiment from customer feedback
- **Complaint Theme** → detected issue type such as billing or service concern
- **Retention Action** → suggested business response

#### **When to use this page**
This page is useful when you want to:
- review one customer case in detail
- test different customer scenarios manually
- simulate churn risk for an individual customer
- understand how feedback changes retention intelligence output

---

### **2) Batch Prediction — Multi-Customer Scoring**

Use the **Batch Prediction** page when you want to score **multiple customers at once** from a CSV file.

#### **How to use**
1. Open the **Batch Prediction** page.
2. Upload a CSV file using the provided upload section.
3. Use the sample template from `data/templates/` if you want the correct input format.
4. Click **Run Batch Prediction**.
5. Wait for the app to process all customer records.

#### **Expected batch output**
For each customer, the system can generate:
- **Churn_Label**
- **Churn_Probability**
- **Risk_Level**
- **Sentiment_Label** *(if feedback is available)*
- **Complaint_Theme**
- **Retention_Action**

#### **What you can do after prediction**
- preview scored customer records inside the app
- identify high-risk customers quickly
- download the scored output CSV
- use the output for CRM-style retention review

#### **When to use this page**
This page is useful for:
- scoring multiple customers at once
- preparing churn-risk customer lists
- building retention intervention lists
- running portfolio/demo business workflows

---

### **3) Business Dashboard — Retention Insights**

Use the **Business Dashboard** page when you want to convert prediction outputs into **business-level retention insights**.

#### **How to use**
1. Open the **Business Dashboard** page.
2. Upload a suitable dataset or use the provided featured/sample data.
3. Review the generated KPIs, charts, and retention summaries.

#### **Typical dashboard insights**
Depending on the dataset and generated outputs, the dashboard can show:
- total customers scored
- number of high-risk customers
- average churn probability
- top complaint themes
- churn segmentation patterns
- retention action distribution
- revenue / customer value style summaries

#### **When to use this page**
This page is useful when you want to:
- understand churn patterns at a business level
- review complaint trends
- prioritize customer retention strategies
- present the project as a business-facing analytics system

---

### **4) Explainability — SHAP Analysis**

Use the **Explainability** page to understand **why the churn model made a prediction**.

#### **How to use**
1. Open the **Explainability** page.
2. Review the SHAP-based feature impact visuals.
3. Observe which features are contributing positively or negatively toward churn risk.

#### **What this helps explain**
- whether tenure increased churn risk
- whether monthly charges pushed the customer toward churn
- how contract type influenced the prediction
- which features were most important overall

#### **When to use this page**
This page is useful for:
- model interpretation
- project demonstrations
- explaining churn drivers in interviews
- increasing trust in the churn model

---

### **5) Insights & History Center**

Use the **Insights & History Center** to revisit previously generated outputs and review stored churn intelligence results.

#### **How to use**
1. Open the **Insights & History Center** page.
2. Browse previously generated prediction outputs.
3. Review historical churn scoring results and retention insights.

#### **When to use this page**
This page is useful when you want to:
- review earlier prediction runs
- revisit scored customer outputs
- inspect previously generated business insights

---

### **6) Help & Info**

Use the **Help & Info** page for a guided overview of the project.

#### **This page includes**
- the business problem behind the project
- explanation of each module
- technology stack summary
- churn + feedback intelligence workflow
- portfolio / project context

This is a useful page for:
- first-time users
- recruiters reviewing the project
- interview walkthroughs
- understanding the app before testing it

---

## 📂 Input Expectations

Retention Copilot supports two broad input styles:

### **A. Manual customer input**
Used in **Single Prediction** for one-customer analysis.

### **B. CSV-based dataset input**
Used in:
- **Batch Prediction**
- **Business Dashboard**

To avoid format issues, use the sample CSV templates provided in:

```bash
data/templates/
```

---

## 💡 Suggested Demo Flow

If you are exploring the project for the first time, this is a good order to follow:

1. Start with **Single Prediction** and test one customer with feedback  
2. Move to **Batch Prediction** and upload a CSV file  
3. Open the **Business Dashboard** to review retention insights  
4. Visit **Explainability** to inspect churn drivers  
5. Open **Help & Info** for the overall project guide  

This flow gives a complete walkthrough of how the project moves from **customer-level churn prediction** to **business-level retention intelligence**.

## 📂 Sample Input / Output Format

Retention Copilot supports both **manual customer input** and **CSV-based batch input** depending on the workflow being used.

---

### **1) Single Prediction — Example Input**

The **Single Prediction** page accepts one customer record at a time through the app interface.

A typical input may include:

| Field | Example Value |
|------|---------------|
| Customer ID | CUST001 |
| Gender | Female |
| Senior Citizen | No |
| Partner | No |
| Dependents | No |
| Tenure | 6 |
| Contract Type | Month-to-month |
| Internet Service | Fiber optic |
| Payment Method | Electronic check |
| Paperless Billing | Yes |
| Monthly Charges | 120.00 |
| Total Charges | 2500.00 |
| High-Value Customer | High Value |
| New Customer | New |
| Customer Feedback | *"Internet is slow, billing is confusing, and support has not been helpful. I may switch to another provider."* |

---

### **2) Single Prediction — Example Output**

For a customer like the one above, the system may generate an output such as:

| Output Field | Example Value |
|-------------|---------------|
| Churn Prediction | Yes – Likely to Churn |
| Churn Probability | 66.8% |
| Risk Level | Medium |
| Feedback Signal | Negative |
| Complaint Theme | Billing Issue |
| Retention Action | Offer billing clarification and a retention discount |

This output combines:
- **structured churn prediction**
- **feedback intelligence**
- **retention recommendation logic**

---

### **3) Batch Prediction — Expected CSV Input**

For **Batch Prediction**, upload a CSV file containing multiple customer records.

A typical dataset can include columns such as:

| Column Name | Description |
|------------|-------------|
| customerID | Unique customer identifier |
| gender | Customer gender |
| SeniorCitizen | Whether customer is a senior citizen |
| Partner | Whether customer has a partner |
| Dependents | Whether customer has dependents |
| tenure | Customer tenure in months |
| PhoneService | Whether phone service is active |
| InternetService | Internet service type |
| Contract | Contract type |
| PaymentMethod | Payment method |
| PaperlessBilling | Paperless billing flag |
| MonthlyCharges | Monthly customer charges |
| TotalCharges | Total amount billed |
| CustomerFeedback | Optional customer feedback text |

> The exact column names may vary depending on how the preprocessing pipeline is configured inside the project.  
> Use the CSV templates inside **`data/templates/`** for the correct format expected by the app.

---

### **4) Batch Prediction — Example Output Columns**

After running batch prediction, the output dataset can contain enriched churn intelligence columns such as:

| Output Column | Description |
|--------------|-------------|
| Churn_Label | Predicted churn outcome |
| Churn_Probability | Predicted probability of churn |
| Risk_Level | Risk category derived from churn score |
| Sentiment_Label | Sentiment from customer feedback |
| Complaint_Theme | Detected complaint category |
| Retention_Action | Suggested retention response |

---

### **5) Example Batch Output Snapshot**

A simplified example of scored output may look like this:

| customerID | Churn_Label | Churn_Probability | Risk_Level | Sentiment_Label | Complaint_Theme | Retention_Action |
|-----------|-------------|------------------|------------|-----------------|-----------------|------------------|
| CUST001 | Yes – Likely to Churn | 0.668 | Medium | Negative | Billing Issue | Offer billing clarification and a retention discount |
| CUST002 | No – Safe Customer | 0.214 | Low | Neutral | General Feedback | No immediate retention action |
| CUST003 | Yes – Likely to Churn | 0.791 | High | Negative | Service Quality Issue | Escalate service issue and offer proactive support |

---

## 📌 Input Notes

### **Single Prediction**
Use this mode when you want to:
- test one customer at a time
- manually simulate churn scenarios
- understand how feedback affects retention outputs

### **Batch Prediction**
Use this mode when you want to:
- score multiple customers at once
- generate a churn-priority list
- analyze churn risk across a dataset
- support CRM / retention campaign workflows

---

## 📁 Recommended Templates

To avoid formatting issues, use the sample files provided in:

```bash
data/templates/
```

These templates are intended to help with:
- **Batch Prediction input formatting**
- **Business Dashboard dataset formatting**

If you are testing the app for the first time, using the provided templates is the easiest way to get started.

## 🧠 Modeling Approach / ML-DL Pipeline

Retention Copilot combines **structured churn prediction** with **feedback intelligence** to create a multimodal customer retention workflow.  
Instead of relying only on customer account data, the project also uses **customer feedback text** to capture dissatisfaction signals and improve retention decision support.

---

## 1) Structured Churn Prediction Pipeline

The first core layer of the project is the **churn prediction model**, which estimates whether a customer is likely to churn based on structured customer/account features.

### Typical structured features used include:
- tenure
- monthly charges
- total charges
- contract type
- payment method
- paperless billing
- internet service type
- partner / dependents / senior citizen indicators
- customer-level engineered flags such as high-value customer or new customer

### Churn prediction workflow
1. Customer account data is collected from the app input form or uploaded CSV.
2. Relevant features are cleaned and transformed.
3. Numeric features are prepared for inference.
4. The feature vector is passed into the trained **XGBoost churn model**.
5. The model returns:
   - **Churn label**
   - **Churn probability**
   - **risk-level signal** used in downstream retention logic

### Final churn model
The final structured churn prediction engine used in the application is:

- **XGBoost**

This model was selected because it provides strong performance for structured tabular churn prediction while remaining practical for deployment inside a business-facing dashboard workflow.

---

## 2) Feedback Intelligence Pipeline

The second core layer of the project is the **feedback intelligence pipeline**.

If customer feedback text is provided, the app performs additional analysis to understand dissatisfaction signals that may explain churn behavior.

### Feedback pipeline workflow
1. Customer feedback text is captured from the input form or uploaded dataset.
2. The text is converted into numerical features using **TF-IDF vectorization**.
3. The transformed text is passed into a **deep learning sentiment model**.
4. The model predicts the feedback sentiment, such as:
   - **Positive**
   - **Neutral**
   - **Negative**
5. A complaint-theme detection layer is applied to infer likely customer pain points.

### Typical complaint themes detected
- Billing Issue
- Service Quality Issue
- Support / Assistance Concern
- General Feedback / Dissatisfaction

### Final feedback model
The feedback intelligence layer uses a **deep learning sentiment model** built with:

- **TensorFlow / Keras**
- **TF-IDF-based text representation**

This allows the system to use free-text customer feedback as a practical signal in retention analysis.

---

## 3) Why combine Churn Prediction + Feedback Intelligence?

A customer may show churn risk because of structured factors such as:
- short tenure
- high monthly charges
- month-to-month contract behavior

But churn can also be driven by dissatisfaction signals that appear only in text, such as:
- billing confusion
- poor support experience
- negative service quality feedback
- frustration with the provider

That is why Retention Copilot uses a **multimodal approach**:

### Structured data helps answer:
- **Who is likely to churn?**

### Feedback intelligence helps answer:
- **Why might they leave?**

Together, they make the system more useful for business-facing retention workflows.

---

## 4) Retention Intelligence Layer

After churn prediction and feedback analysis are completed, the outputs are combined into a **retention intelligence layer**.

This layer is responsible for generating:
- **risk level**
- **feedback signal**
- **complaint theme**
- **retention action recommendation**

### Example retention logic
Depending on churn risk and complaint type, the app can recommend actions such as:
- offer billing clarification and a retention discount
- escalate service quality issues
- provide proactive support outreach
- monitor lower-risk customers without immediate intervention

This turns the project from a pure prediction model into a **decision-support system for customer retention**.

---

## 5) Batch Scoring Workflow

The same intelligence pipeline can also be applied to multiple customers at once through the **Batch Prediction** module.

### Batch workflow
1. Upload a CSV file containing customer records
2. Run churn prediction across all rows
3. Run feedback intelligence where customer feedback text is available
4. Generate enriched outputs such as:
   - churn label
   - churn probability
   - risk level
   - sentiment label
   - complaint theme
   - retention action
5. Preview and download the scored output

This makes the project useful not only for single-customer review, but also for **CRM / analyst-style retention workflows**.

---

## 6) Explainability Layer

To improve interpretability, the churn model is supported by **SHAP-based explainability**.

This helps analyze:
- which features pushed a customer toward churn
- which features reduced churn risk
- how tenure, charges, contract type, and billing behavior influenced the model

This layer is especially useful for:
- explaining predictions during interviews
- understanding model behavior
- building trust in churn-risk outputs

---

## 7) Business Dashboard Layer

Once predictions are generated, the project surfaces business-facing insights through the dashboard layer.

This includes:
- churn distribution summaries
- high-risk customer counts
- average churn probability
- complaint theme analysis
- retention action distribution
- customer segmentation and retention insight views

This makes the project feel closer to a **real retention analytics application** rather than a notebook-only model demo.

---

## 8) Summary of the Full Pipeline

At a high level, Retention Copilot follows this flow:

```text
Customer Data / CSV Input
        │
        ├── Structured Churn Prediction (XGBoost)
        │       ├── churn label
        │       ├── churn probability
        │       └── risk signal
        │
        ├── Feedback Intelligence (TF-IDF + Deep Learning)
        │       ├── sentiment label
        │       └── complaint theme
        │
        └── Retention Intelligence Layer
                ├── risk level
                ├── complaint interpretation
                ├── retention action recommendation
                ├── dashboard insights
                └── explainability / history / reporting outputs
```

---

## 9) Why this pipeline is portfolio-worthy

This project demonstrates more than a standard churn model because it combines:

- **structured ML prediction**
- **deep learning / NLP feedback analysis**
- **business-facing retention recommendations**
- **batch scoring workflows**
- **dashboard analytics**
- **explainability with SHAP**
- **end-to-end Streamlit productization**

That combination makes Retention Copilot a stronger portfolio project for **Machine Learning, Data Science, and AI/ML engineering roles**.

## 💼 Business Value / Use Cases

Retention Copilot is designed as more than a churn prediction demo — it is framed as a **customer retention intelligence system** that connects machine learning outputs with practical business decision-making.

The project is especially relevant for businesses that want to reduce customer churn, understand dissatisfaction patterns, and prioritize retention efforts using both **structured customer data** and **feedback signals**.

---

## 1) Business Value of the System

Customer churn directly affects:
- recurring revenue
- customer lifetime value
- marketing and acquisition costs
- long-term business growth

A business does not just need to know **whether a customer may churn**.  
It also needs to understand:

- **which customers should be prioritized first**
- **what dissatisfaction signal is visible**
- **why the customer may be unhappy**
- **what retention action should be taken next**

Retention Copilot is built to support that workflow by combining:

- **churn prediction**
- **feedback intelligence**
- **complaint theme detection**
- **retention action recommendation**
- **business dashboard insights**

This makes the output more actionable than a standalone churn score.

---

## 2) How Retention Copilot Creates Business Value

### **A. Identifies customers likely to churn**
The app predicts churn probability for individual customers or uploaded customer datasets, helping teams identify which customers may require intervention.

### **B. Adds context through feedback intelligence**
If customer feedback is available, the system analyzes it to identify:
- negative sentiment
- dissatisfaction patterns
- likely complaint themes such as billing or service issues

This helps move from **“customer is risky”** to **“customer is risky because of a specific dissatisfaction signal.”**

### **C. Supports prioritization**
By generating churn probability, risk level, complaint theme, and retention action together, the app helps users focus on:
- high-risk customers
- customers with negative sentiment
- customers requiring proactive support or discount-based intervention

### **D. Converts predictions into action**
The retention intelligence layer makes the system more useful for business workflows by suggesting possible next steps such as:
- billing clarification
- service escalation
- proactive support outreach
- monitoring lower-risk customers

### **E. Improves business visibility through dashboards**
The Business Dashboard helps summarize:
- churn distribution
- complaint patterns
- average churn risk
- retention action trends
- customer-level risk concentration

This makes it easier to communicate churn insights at a business level.

---

## 3) Example Business Use Cases

### **Use Case 1: CRM / Retention Team Prioritization**
A retention manager can upload a customer dataset and quickly identify:
- which customers are at highest risk
- which customers are showing negative feedback signals
- which customers should be contacted first

This supports targeted retention campaigns rather than broad, inefficient outreach.

---

### **Use Case 2: Customer Support Escalation**
If a customer provides negative feedback mentioning billing confusion or poor service quality, the app can flag:
- negative feedback signal
- likely complaint theme
- retention action suggestion

This can help support or account teams escalate the right cases faster.

---

### **Use Case 3: Analyst-Led Churn Review**
A data analyst can use the batch scoring and dashboard modules to:
- score a full customer dataset
- study churn-risk patterns
- analyze complaint distributions
- review risk segmentation trends
- present retention insights to business stakeholders

---

### **Use Case 4: Portfolio / Interview Demonstration**
From a portfolio perspective, the project demonstrates how to move from:
- a churn model
to
- an end-to-end retention intelligence application

It shows the ability to combine:
- machine learning
- deep learning / NLP
- explainability
- dashboarding
- business-facing decision support

---

## 4) Who Can Use This System?

Retention Copilot is designed to be understandable across both **technical** and **business** contexts.

### **Potential users include:**

#### **CRM / Retention Managers**
Use the system to:
- identify high-risk customers
- prioritize retention outreach
- review dissatisfaction themes
- guide intervention decisions

#### **Business Analysts / Data Analysts**
Use the system to:
- score customer datasets
- analyze churn-risk patterns
- generate dashboard-based retention insights
- review complaint and sentiment distributions

#### **Data Science / ML Learners**
Use the system to study:
- churn prediction workflows
- multimodal AI project design
- sentiment analysis integration
- SHAP explainability
- end-to-end ML application development

#### **Recruiters / Interviewers**
Use the project as a demonstration of:
- business problem framing
- applied machine learning
- NLP integration
- productized analytics workflows
- dashboard-driven decision support

---

## 5) Why This Project Matters in a Portfolio

Many churn projects stop at:
- training a classifier
- showing churn yes/no
- plotting a few evaluation charts

Retention Copilot is more valuable because it frames churn as a **business intelligence and retention action problem**.

### It demonstrates:
- predictive modeling on structured data
- sentiment / feedback intelligence from text
- complaint theme extraction
- retention recommendation logic
- business dashboard reporting
- explainability with SHAP
- end-to-end Streamlit application development

That makes it a stronger portfolio project for roles such as:
- **Machine Learning Engineer**
- **Data Scientist**
- **Data Analyst**
- **AI / ML Developer**
- **Applied AI Engineer**

---

## 6) Summary

Retention Copilot creates value by helping answer three practical business questions:

1. **Who is likely to churn?**  
2. **Why might they leave?**  
3. **What should the business do next?**

By combining **churn prediction + feedback intelligence + retention action support**, the project moves beyond a basic churn model and becomes a more realistic **customer retention decision-support system**.

## 🚀 Future Improvements

Retention Copilot is designed as a portfolio-grade **customer retention intelligence platform**, and there are several directions in which it can be extended to become even more production-oriented and business-ready.

The current version focuses on **churn prediction, feedback intelligence, retention recommendations, dashboards, and explainability**. Future versions can expand both the **technical depth** and the **business value** of the system.

---

## 1) Stronger Retention Intelligence Layer

The current system recommends retention actions using churn risk, sentiment, and complaint themes.  
A more advanced version could include a richer **decision engine** for action prioritization.

### Possible upgrades:
- personalized retention actions based on customer segment
- contract-specific retention strategies
- discount / offer recommendation logic
- next-best-action ranking for high-risk customers
- separate strategies for new vs loyal / long-tenure customers

This would move the system closer to a **real CRM decision-support assistant**.

---

## 2) Improved Complaint Theme Detection

The current project includes complaint-theme identification to infer likely customer issues such as billing or service-related dissatisfaction.

Future versions could improve this layer by:
- using a larger complaint taxonomy
- supporting multi-label complaint detection
- distinguishing between billing, service quality, support delay, pricing dissatisfaction, and technical outage complaints more precisely
- using more robust NLP classification models for complaint understanding

This would make the feedback intelligence layer more informative for retention teams.

---

## 3) More Advanced NLP / LLM-Based Feedback Intelligence

The current version uses **TF-IDF + deep learning sentiment analysis** for customer feedback.  
A future version could expand this into a more advanced language-intelligence layer.

### Possible directions:
- transformer-based sentiment models
- zero-shot complaint categorization
- summarization of customer complaints
- automatic generation of support notes from feedback
- LLM-assisted explanation of why a customer is at risk
- multilingual feedback understanding

This would make the project more aligned with modern **GenAI + customer analytics** workflows.

---

## 4) Better Explainability and Decision Transparency

The current system includes SHAP-based churn explainability.  
This can be extended further to provide richer decision transparency.

### Potential improvements:
- customer-level SHAP explanation cards
- comparison of SHAP explanations across customer segments
- feature drift monitoring for churn drivers
- explainability summaries inside exported reports
- clearer business-language explanations for non-technical users

This would improve trust and usability for both analysts and business teams.

---

## 5) Real-Time / API-Based Inference

Currently, Retention Copilot is used through a Streamlit app workflow.  
A future production-oriented version could expose the intelligence pipeline through APIs.

### Possible upgrades:
- **FastAPI** or **Flask** API for churn prediction and feedback scoring
- endpoint for single-customer scoring
- endpoint for batch scoring
- endpoint for dashboard-ready retention summaries
- integration with external CRM tools or internal business applications

This would make the system easier to plug into real operational workflows.

---

## 6) Authentication, Roles, and Access Control

The current app is portfolio-focused and designed for local/demo usage.  
A more production-ready version could include user authentication and access control.

### Potential enhancements:
- secure login system
- role-based access for CRM managers, analysts, and admins
- restricted access to dashboards / history / reports
- audit logs for prediction activity

This would make the project more realistic as an enterprise-facing analytics application.

---

## 7) Cloud Deployment and Scalable Storage

A future version could move beyond local execution and support cloud deployment.

### Possible improvements:
- deploy the app on **Render**, **Railway**, **AWS**, or **Azure**
- move prediction history from SQLite to PostgreSQL / MySQL
- store generated reports and scored outputs in cloud storage
- support larger datasets and better concurrent usage handling

This would improve scalability and make the app more deployment-ready.

---

## 8) Monitoring and ML Operations Enhancements

A more advanced version of the project could include basic MLOps practices.

### Potential upgrades:
- model version tracking
- automated retraining workflows
- dataset drift monitoring
- prediction logging and performance tracking
- evaluation dashboards for model health over time

This would strengthen the project from an ML engineering perspective.

---

## 9) Richer Business Dashboards and KPI Tracking

The Business Dashboard can be extended further to support deeper business analysis.

### Possible additions:
- churn trends over time
- revenue-at-risk forecasting
- customer lifetime value (CLV) retention views
- retention campaign performance simulation
- churn segmentation by geography, plan type, or support category
- downloadable executive summaries for stakeholders

This would make the project more useful for business reporting and strategic retention planning.

---

## 10) CRM / Support System Integration

Retention Copilot can also be extended toward operational CRM integration.

### Example future integrations:
- Salesforce
- Zoho CRM
- HubSpot
- Zendesk / Freshdesk style support workflows
- automated ticket prioritization based on churn risk + complaint signals

This would help bridge the gap between **predictive analytics** and **actual customer operations**.

---

## 11) Stronger Portfolio / Product Direction

As a portfolio project, Retention Copilot already demonstrates:
- machine learning for churn prediction
- deep learning / NLP for feedback intelligence
- explainability with SHAP
- dashboard-based business insights
- end-to-end Streamlit productization

Future versions can strengthen the project further by turning it into:
- a **multi-role retention analytics platform**
- a **GenAI-assisted customer retention copilot**
- a **production-style ML decision-support system**

---

## 12) Summary

The current version of Retention Copilot already functions as a **multimodal customer retention intelligence application**.  
Future improvements can make it even stronger by expanding:

- **retention decision logic**
- **complaint intelligence**
- **LLM / advanced NLP capabilities**
- **deployment and API readiness**
- **dashboard depth**
- **MLOps maturity**
- **CRM integration**

These enhancements would move the project closer to a **production-ready AI retention platform** rather than only a portfolio prototype.

## 👩‍💻 About the Developer

**Pooja Singh**  
Final-year **B.E. Computer Science & Engineering** student with a strong interest in **Machine Learning, Data Science, and AI-driven product development**.  
Retention Copilot reflects my focus on building projects that combine **predictive modeling, NLP, explainability, and business-facing analytics workflows** rather than standalone notebook experiments.

I enjoy working on projects that sit at the intersection of:
- **Machine Learning**
- **Applied AI / NLP**
- **Data-driven business problem solving**
- **Interactive analytics applications**

Retention Copilot was built as a portfolio project to demonstrate how AI can be used not only to make predictions, but also to support **business decision-making through retention intelligence, feedback analysis, and explainable insights**.

### **Core areas reflected in this project**
- Customer churn prediction using structured ML models
- Feedback intelligence using deep learning + NLP
- Business dashboard design for retention insights
- SHAP-based explainability for model transparency
- End-to-end application development with Streamlit

### **Connect**
- **GitHub:** https://github.com/Pooja-314

> This project is part of my broader effort to build portfolio projects that are practical, business-oriented, and aligned with **AI/ML, Data Science, and analytics roles**.

## 📄 License

This project is licensed under the **MIT License**.

You are free to:
- use
- modify
- distribute
- adapt

the project for personal, academic, or learning purposes, subject to the terms of the license.

See the [LICENSE](LICENSE) file for full details.