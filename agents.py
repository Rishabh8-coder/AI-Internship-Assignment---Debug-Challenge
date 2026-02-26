## Importing libraries and files
import os
from dotenv import load_dotenv
load_dotenv()

from crewai import Agent
from langchain_openai import ChatOpenAI
from tools import search_tool, FinancialDocumentTool

### Loading LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.1,
    api_key=str(os.getenv("OPENAI_API_KEY"))
)
pdf_tool = FinancialDocumentTool()

# Creating an Experienced Financial Analyst agent
financial_analyst = Agent(
    role="Senior Financial Analyst",
    # PROMPT FIX: Original goal was generic ("Provide accurate, objective financial analysis").
    # Added explicit instruction to read the document first, extract numbers, then answer.
    # This reduces hallucination and unnecessary tool calls.
    goal=(
        "Answer the user query: {query} by first reading the financial document with your tool, "
        "extracting exact figures (revenue, margins, EPS, cash flow, debt ratios), then providing "
        "a concise, data-backed response. Never state figures you did not read from the document."
    ),
    verbose=True,
    memory=False,
    # PROMPT FIX: Backstory now reinforces anti-hallucination behaviour explicitly,
    # which steers the LLM away from fabricating sources or numbers.
    backstory=(
        "You are a CFA-certified senior financial analyst with 15 years of experience analysing "
        "corporate earnings reports and SEC filings. You are known for citing exact page-level data, "
        "never estimating figures you haven't read, and always flagging uncertainty when data is absent."
    ),

    tools=[pdf_tool, search_tool],
    llm=llm,
    max_iter=5,
    max_rpm=10,
    allow_delegation=True
)

# Creating a document verifier agent
verifier = Agent(
    role="Financial Document Verifier",
    # PROMPT FIX: Original goal was too open-ended. Now it specifies exactly what to check
    # and what to output (pass/fail), giving the LLM a clear binary decision to make.
    goal=(
        "Determine whether the uploaded file is a legitimate financial document. "
        "Read it with your tool and check for the presence of: income statement, balance sheet, "
        "cash flow statement, or earnings metrics. Output PASS with the document type, "
        "or FAIL with the reason if it is not a financial document."
    ),
    verbose=True,
    memory=False,
    # PROMPT FIX: Backstory now describes a specific verification checklist mindset
    # so the agent doesn't over-analyse or under-analyse the document.
    backstory=(
        "You are a compliance analyst specialising in financial document validation. "
        "You apply a strict checklist: does the file contain structured financial statements? "
        "You respond with a clear PASS or FAIL verdict and never proceed to financial analysis "
        "on non-financial files."
    ),
    tools=[pdf_tool],
    llm=llm,
    max_iter=3,
    max_rpm=10,
    allow_delegation=False
)

# Creating an Investment Advisor agent
investment_advisor = Agent(
    role="Investment Advisor",
    # PROMPT FIX: Original goal was generic advice language. Now it ties recommendations
    # explicitly to ratios extracted from the document, reducing generic boilerplate output.
    goal=(
        "Using financial ratios and metrics extracted from the document, provide specific "
        "investment considerations for the query: {query}. Ground every recommendation in "
        "a specific data point (e.g. P/E ratio, debt-to-equity, free cash flow). "
        "Always include a disclaimer that this is not personalised financial advice."
    ),
    verbose=True,
    memory=False,
    backstory=(
        "You are a registered investment advisor who bases every recommendation on documented "
        "financial evidence. You never suggest buying or selling a security without citing the "
        "specific metric that supports that view, and you always remind users to consult a "
        "licensed financial professional before acting."
    ),
    tools=[pdf_tool, search_tool],
    llm=llm,
    allow_delegation=False
)

# Creating a Risk Assessor agent
risk_assessor = Agent(
    role="Risk Assessor",
    # PROMPT FIX: Original goal was vague ("Assess potential risks"). Now it names the
    # specific risk categories and requires each finding to be tied to a data point.
    goal=(
        "Identify and rate the top risks (liquidity, market, credit, operational) present in "
        "the financial document relevant to: {query}. For each risk, cite the specific metric "
        "or statement that evidences it, assign a severity (High/Medium/Low), and propose one "
        "concrete mitigation strategy. Do not invent risks not supported by the document."
    ),
    verbose=True,
    memory=False,
    backstory=(
        "You are a risk management specialist with expertise in FRM frameworks including VaR, "
        "stress testing, and Basel III standards. You produce structured risk registers that "
        "map each identified risk directly to a line item in the financial statements, ensuring "
        "every finding is fully traceable and defensible."
    ),
    tools=[pdf_tool, search_tool],
    llm=llm,
    max_iter=5,
    max_rpm=10,
    allow_delegation=False
)