
import os
import json
import pandas as pd

from typing import TypedDict
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

from src.analysis import (
    get_sales_by_month,
    get_top_products,
    get_top_states,
    get_order_status,
    get_average_price,
    get_category_report
)

from src.customer_analysis import customer_inactivity
from src.ml_models import forecast_sales


# Load environment variables
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# Shared state between agents
class AgentState(TypedDict):
    question: str
    route: str
    data_result: str
    ml_result: str
    final_answer: str


# --------------------------------
# 1. SUPERVISOR AGENT
# --------------------------------

def supervisor(state):

    prompt = f"""
    You are the supervisor of a business analytics multi-agent system.

    Select the agents required to answer the user's question.

    Available routes:

    data = Sales, products, categories, states, order status,
           average price and business data analysis.

    ml = Sales forecasting and customer inactivity analysis.

    both = The question requires both business data analysis
           and machine learning.

    Return only valid JSON.

    Example:
    {{"route": "data"}}

    User question: {state['question']}
    """
    print("Supervisor: calling Gemini...", flush=True)
    response = llm.invoke(prompt).content
    print("Supervisor: Gemini response received.", flush=True)    

    # Handle Gemini response
    if isinstance(response, list):
        response = "".join(
            item.get("text", "")
            for item in response
            if isinstance(item, dict)
        )

    try:
        response = response.strip()

        if response.startswith("```"):
            response = response.replace("```json", "").replace("```", "").strip()

        result = json.loads(response)
        route = result.get("route", "data").lower()

    except (json.JSONDecodeError, AttributeError, TypeError):
        route = "data"

    if route not in ["data", "ml", "both"]:
        route = "data"

    print(f"\nSupervisor selected: {route}")

    return {"route": route}


# --------------------------------
# 2. DATA ANALYST AGENT
# --------------------------------

def data_agent(state):

    df = pd.read_csv("data/processed/olist_analysis.csv")

    question = state["question"].lower()

    if "categor" in question or "product" in question:

        result = get_category_report(df)

        output = json.dumps(result, indent=2, default=str)

    elif "state" in question or "region" in question:

        result = get_top_states(df)

        output = result.to_json(orient="records", indent=2)

    elif "status" in question:

        result = get_order_status(df)

        output = result.to_json(orient="records", indent=2)

    elif "average price" in question or "mean price" in question:

        result = get_average_price(df)

        output = json.dumps({
            "average_product_price": round(float(result), 2),
            "currency": "BRL (R$)"
        })

    else:

        result = get_sales_by_month(df)

        output = result.to_json(orient="records", indent=2)

    print("\nData Analyst Agent completed.")

    return {"data_result": output}


# --------------------------------
# 3. MACHINE LEARNING AGENT
# --------------------------------

def ml_agent(state):

    df = pd.read_csv(
        "data/processed/olist_analysis.csv",
        parse_dates=["order_purchase_timestamp"]
    )

    question = state["question"].lower()

    if "inactive" in question or "customer" in question:

        result = customer_inactivity(df)

        output = result.head(10).to_json(
            orient="records",
            indent=2
        )

    else:

        prediction, mae = forecast_sales(df)

        output = json.dumps({
            "predicted_next_month_revenue": round(float(prediction), 2),
            "mae": round(float(mae), 2),
            "currency": "BRL (R$)"
        }, indent=2)

    print("\nML Agent completed.")

    return {"ml_result": output}


# --------------------------------
# 4. INSIGHT AGENT
# --------------------------------


def insight_agent(state):

    prompt = f"""
    You are a professional Business Intelligence Analyst.

    USER QUESTION:
    {state['question']}

    VERIFIED DATA ANALYSIS:
    {state.get('data_result') or 'Not requested'}

    MACHINE LEARNING RESULTS:
    {state.get('ml_result') or 'Not requested'}

    YOUR TASK:

    1. Summarize the analysis.
    2. Present important numerical findings.
    3. Explain revenue concentration.
    4. Identify business opportunities.
    5. Give practical recommendations.
    6. Explain limitations of the analysis.

    IMPORTANT RULES:

    - Use only numerical values provided by Python.
    - Never invent totals, percentages or statistics.
    - Do not independently calculate new numerical values.
    - Use Brazilian Real (R$) for monetary values.
    - Explain that revenue represents item prices,
      excluding freight charges.
    - Mention the actual dataset date range.
    - Clearly distinguish findings from recommendations.
    - Do not describe inactivity analysis as proven churn prediction.

    Format the answer with headings, tables and bullet points.
    """

    response = llm.invoke(prompt)

    content = response.content

    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    return {"final_answer": content}
 


# --------------------------------
# 5. LANGGRAPH ROUTING
# --------------------------------

def after_supervisor(state):

    if state["route"] == "data":
        return "data_agent"

    elif state["route"] == "ml":
        return "ml_agent"

    else:
        return "data_agent"


def after_data(state):

    if state["route"] == "both":
        return "ml_agent"

    return "insight_agent"


# --------------------------------
# 6. BUILD MULTI-AGENT GRAPH
# --------------------------------

workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor)
workflow.add_node("data_agent", data_agent)
workflow.add_node("ml_agent", ml_agent)
workflow.add_node("insight_agent", insight_agent)

workflow.set_entry_point("supervisor")

workflow.add_conditional_edges(
    "supervisor",
    after_supervisor,
    {
        "data_agent": "data_agent",
        "ml_agent": "ml_agent"
    }
)

workflow.add_conditional_edges(
    "data_agent",
    after_data,
    {
        "ml_agent": "ml_agent",
        "insight_agent": "insight_agent"
    }
)

workflow.add_edge("ml_agent", "insight_agent")
workflow.add_edge("insight_agent", END)

app = workflow.compile()


# --------------------------------
# 7. RUN THE SYSTEM
# --------------------------------

def ask_question(question):

    result = app.invoke({
        "question": question,
        "route": "",
        "data_result": "",
        "ml_result": "",
        "final_answer": ""
    })

    return result["final_answer"]


if __name__ == "__main__":

    question = input("\nAsk your business question: ")

    answer = ask_question(question)

    print("\n========== FINAL ANSWER ==========\n")
    print(answer)

