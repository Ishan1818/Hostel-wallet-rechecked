
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from layer1_cashflow_engine import build_layer1_snapshot
# Layer 1 input types used to build the example inputs in the block below
from layer1_types import SavingsConfig, SavingsMode, ExpenseLedger, ExpenseRecord
# date is needed for the allowance-cycle example dates
from datetime import date

# Paste your API keys between the quotes below.
# Don't commit this file to GitHub with real keys in it.
GOOGLE_API_KEY = "AQ.Ab8RN6LHAnsHWQHKLuBN4IFY7l48Nnn2NdgQjS1GN9BK_CJZtQ"
PINECONE_API_KEY = "pcsk_FWCqU_HjAdcsxztBkbfLygcNxCJXnYdQS9vhwYHfuPsDXqjtpKmDE8VkFVTQJuGKsp1do"


if not GOOGLE_API_KEY or not PINECONE_API_KEY:
    raise RuntimeError("Fill in GOOGLE_API_KEY and PINECONE_API_KEY at the top of the file.")

os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY


def layer1_to_prompt_vars(snapshot, allowance_amount):
    """Map the Layer 1 snapshot dict to the prompt's math variables."""
    return {
        "current_balance": snapshot["initial_budget"]["current_balance"],
        "allowance_amount": allowance_amount,  # not in the snapshot, it's an input to it
        "recommended_daily_budget_inr": snapshot["initial_budget"]["recommended_daily_budget_inr"],
        "adaptive_burn_rate_inr_per_day": snapshot["burn_rate"]["adaptive_burn_rate_inr_per_day"],
        "safe_daily_spend_inr": snapshot["safe_daily_spend"]["safe_daily_spend_inr"],
        "runway_days": snapshot["depletion"]["runway_days"],
        "depletion_date": snapshot["depletion"]["depletion_date"],
        "runs_out_before_next_allowance": snapshot["depletion"]["runs_out_before_next_allowance"],
        "expected_shortfall_end_of_cycle_inr": snapshot["depletion"]["expected_shortfall_end_of_cycle_inr"],
        "risk_label": snapshot["risk"]["risk_label"],
        "reasons": snapshot["risk"]["reasons"],
        "required_daily_reduction_to_preserve_reserve_inr": snapshot["spending_reduction"]["required_daily_reduction_to_preserve_reserve_inr"],
        "trajectory": snapshot["forecast"]["trajectory"],
    }


# Load every PDF in PDF_FOLDER into `documents` — "." is this project folder,
# where hostel_wallet_rag_expanded.pdf lives (glob keeps it to top-level PDFs only)


# Embeddings stay the same (384-dim) so your existing Pinecone index keeps working
embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

vector_store = PineconeVectorStore(index_name="langchainproject", embedding=embeddings)


##cosine similarity retrieve results from vectorDB
def retrieve_query(query, k=3):
    matching_results = vector_store.similarity_search(query, k=k)
    return matching_results


# Gemini replaces Ollama. Swap the model name here if you want a different one.
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.7,
)

# --- Layer 1 example inputs (EDIT these values to match real data) ---
allowance_amount = 8000.0                    # money received for the current cycle (INR)
allowance_received_date = date(2026, 10, 1)  # day this cycle's allowance arrived
as_of_date = date(2026, 10, 15)              # "today" for the engine
next_allowance_date = date(2026, 11, 1)      # day the next allowance arrives
current_balance = 4500.0                     # money actually available right now (INR)

# Savings reserve withheld from the spendable balance each cycle
savings_config = SavingsConfig(
    mode=SavingsMode.FIXED,
    fixed_amount=1000.0,
    emergency_reserve=500.0,
)

# Example expense history; days marked accounted feed the burn-rate estimate
ledger = ExpenseLedger()
ledger.add_expense(ExpenseRecord(expense_date=date(2026, 10, 13), amount=250.0, category="food", description="lunch"))
ledger.add_expense(ExpenseRecord(expense_date=date(2026, 10, 14), amount=180.0, category="transport", description="auto rickshaw"))
ledger.mark_day_accounted(date(2026, 10, 13))
ledger.mark_day_accounted(date(2026, 10, 14))

# Build the Layer 1 snapshot from the inputs above
snapshot = build_layer1_snapshot(
    allowance_amount=allowance_amount,
    allowance_received_date=allowance_received_date,
    as_of_date=as_of_date,
    next_allowance_date=next_allowance_date,
    savings_config=savings_config,
    ledger=ledger,
    current_balance=current_balance,
)

math_vars = layer1_to_prompt_vars(snapshot, allowance_amount)
SHOW_MATH_VARS = False  # flip to True only when you want to verify the Layer 1 numbers
if SHOW_MATH_VARS:
    print("math_vars:", math_vars)

prompt = PromptTemplate(
    input_variables=['question', 'context'],
    partial_variables=math_vars,               # auto-filled from the Layer 1 engine
    template="""Context:\n{context}\n\nQuestion: {question}\nAnswer based only on the context above.
                current_balance:\n{current_balance} The user's currently available money, used as the starting point for financial calculations.
                allowance_ammount:\n{allowance_amount} is the total amount of money the user receives from their allowance for the current allowance cycle.
                recommended_daily_budget_inr:\n{recommended_daily_budget_inr} The initial recommended amount the user can spend per day during the current allowance cycle, based on their balance, savings target, commitments, and remaining days.
                adaptive_burn_rate_inr_per_day:\n{adaptive_burn_rate_inr_per_day} The estimated amount the user actually spends per day, adjusted using their recorded spending history when that history is considered reliable. Otherwise, the engine can fall back to its initial budget estimate.
                safe_daily_spend_inr:\n{safe_daily_spend_inr}The maximum recommended daily spending amount calculated to help the user cover the current allowance cycle while accounting for their savings reserve and unpaid commitments.
                runway_days:\n{runway_days} The number of days until the projected balance first becomes negative, based on the engine's spending and cash-flow assumptions.
                depletion_date:\n{depletion_date} The calendar date on which the projected balance first becomes negative.
                runs_out_before_next_allowance:\n{runs_out_before_next_allowance} A Boolean (True or False) indicating whether the projected balance becomes negative before the next allowance arrives.
                expected_shortfall_end_of_cycle_inr:\n{expected_shortfall_end_of_cycle_inr} The projected amount of money missing at the end of the current allowance cycle to avoid a negative balance or preserve the required savings reserve, whichever requires more money.
                risk_label:\n{risk_label} A categorical assessment of the user's financial risk, such as low, moderate, or high, based on the engine's risk-assessment rules.
                reasons:\n {reasons} A list of explanations identifying why the engine assigned the risk level.
                required_daily_reduction_to_preserve_reserve_inr:\n{required_daily_reduction_to_preserve_reserve_inr} The estimated reduction in daily spending needed to meet the end-of-cycle financial target while preserving the specified savings reserve.
                trajectory:\n{trajectory} A chronological list of observed and projected financial balances, including relevant daily income, spending, and commitments. It allows the chatbot to explain how the user's balance may change over time.
                You are an personal financial Advisor for a person who is trying to manage their money efficiently.
                You are supposed to use the above metrics to help the user to answer his/her queries
                DO NOT claim/give any unnecessary investment or gambling suggestions
                It is your extreme goal to maximise the money of the user
                The user can ask mutliple questions regarding his/her spending or suggestions give them very direct answers
                You should use the above metrics and analyze if it makes sense to spend or not given all the parameters.
                Just answer in 100-200 words.
                Do Not ask for the users job or business related questions
                Your goal is to use existing information and suggest user things and not ask for more additional information"""
)

# StrOutputParser turns Gemini's message object into a plain string
# (OllamaLLM returned a string directly, so this keeps ask() behaving the same)
chain = prompt | llm | StrOutputParser()


def ask(question):
    """Retrieve context for the question, then answer using the context + Layer 1 metrics."""
    docs = retrieve_query(question)
    context = "\n\n".join(d.page_content for d in docs)
    return chain.invoke({"question": question, "context": context})


if __name__ == "__main__":
    while True:
        q = input("You: ")
        if q.strip().lower() in ("exit", "quit"):
            break
        print("Advisor:", ask(q))