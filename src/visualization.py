"""Plotly chart builders for the Loan Default Stacking Classifier Dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

PALETTE = px.colors.qualitative.Bold


def plot_default_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["Default"].value_counts().reset_index()
    counts.columns = ["Default", "Count"]
    counts["Label"] = counts["Default"].map({0: "No Default", 1: "Default"})
    fig = px.bar(
        counts, x="Label", y="Count", color="Label",
        title="Default vs Non-Default Distribution",
        color_discrete_sequence=[PALETTE[2], PALETTE[0]],
        template="plotly_white",
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_interest_rate_by_grade(df: pd.DataFrame) -> go.Figure:
    fig = px.box(
        df, x="Loan_Grade", y="Interest_Rate",
        color="Loan_Grade",
        title="Interest Rate Distribution by Loan Grade",
        labels={"Interest_Rate": "Interest Rate (%)", "Loan_Grade": "Loan Grade"},
        color_discrete_sequence=PALETTE,
        template="plotly_white",
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_default_rate_by_grade(df: pd.DataFrame) -> go.Figure:
    rate = df.groupby("Loan_Grade")["Default"].mean().reset_index()
    rate["Default_Rate"] = rate["Default"] * 100
    fig = px.bar(
        rate, x="Loan_Grade", y="Default_Rate",
        color="Loan_Grade",
        title="Default Rate (%) by Loan Grade",
        labels={"Default_Rate": "Default Rate (%)", "Loan_Grade": "Loan Grade"},
        color_discrete_sequence=PALETTE,
        template="plotly_white",
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_income_vs_dti(df: pd.DataFrame) -> go.Figure:
    sample = df.sample(min(800, len(df)), random_state=1)
    fig = px.scatter(
        sample, x="Annual_Income", y="DTI",
        color=sample["Default"].map({0: "No Default", 1: "Default"}),
        title="Annual Income vs Debt-to-Income Ratio",
        labels={"Annual_Income": "Annual Income ($)", "DTI": "DTI Ratio", "color": "Outcome"},
        opacity=0.65,
        color_discrete_map={"No Default": PALETTE[2], "Default": PALETTE[0]},
        template="plotly_white",
    )
    return fig


def plot_heatmap(df: pd.DataFrame) -> go.Figure:
    numeric = df.select_dtypes(include=[float, int])
    corr = numeric.corr().round(2)
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=corr.values,
        texttemplate="%{text}",
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title="Feature Correlation Heatmap",
        template="plotly_white",
        height=560,
    )
    return fig


def plot_confusion_matrix(cm: np.ndarray) -> go.Figure:
    labels = ["No Default", "Default"]
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale="Blues",
        text=cm,
        texttemplate="%{text}",
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        template="plotly_white",
    )
    return fig


def plot_roc_curve(y_test: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    from sklearn.metrics import auc
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        line=dict(color=PALETTE[0], width=2.5),
        name=f"Stacking (AUC = {roc_auc:.3f})",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="grey", dash="dash"),
        name="Random Classifier",
    ))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_white",
        legend=dict(x=0.6, y=0.1),
    )
    return fig


def plot_probability_histogram(y_test: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    df_prob = pd.DataFrame({"Probability": y_prob, "Actual": y_test})
    df_prob["Outcome"] = df_prob["Actual"].map({0: "No Default", 1: "Default"})
    fig = px.histogram(
        df_prob, x="Probability", color="Outcome", nbins=50,
        barmode="overlay",
        title="Predicted Probability Distribution by Outcome",
        labels={"Probability": "Predicted Default Probability"},
        color_discrete_map={"No Default": PALETTE[2], "Default": PALETTE[0]},
        opacity=0.72,
        template="plotly_white",
    )
    return fig
