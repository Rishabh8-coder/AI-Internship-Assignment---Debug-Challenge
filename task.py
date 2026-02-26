## Importing libraries and files
from crewai import Task
from agents import financial_analyst, verifier
from tools import search_tool, FinancialDocumentTool
pdf_reader_tool = FinancialDocumentTool()

## Task 1: Analyze Financial Document
analyze_financial_document = Task(
    # PROMPT FIX: Original description had loose instructions like "search the internet"
    # without constraining when to do so. Rewritten to enforce a read-first, then answer
    # workflow, and explicitly prohibits fabricating URLs.
    description="""You are answering this user query about a financial document: {query}

Follow these steps in order:
1. Call your read_data_tool to load the full document — do NOT skip this step.
2. Identify and extract the exact financial metrics relevant to the query 
   (e.g. revenue, gross margin, operating income, EPS, free cash flow, debt ratios).
3. Only if the query requires external benchmarks or recent market data, use the search tool 
   with a specific search query (e.g. "Tesla Q2 2025 analyst consensus EPS").
4. Compose your answer referencing only figures you actually read or found. 
   If a figure is unavailable, state that explicitly rather than estimating.
5. Cite URLs only if you retrieved them via search; never invent or guess URLs.""",

    expected_output="""A structured response with these clearly labelled sections:
## Query Answer
Direct, specific answer to: {query}

## Supporting Financial Metrics
Table or list of exact figures from the document (metric | value | source page/section).

## Market Context (only if searched)
Brief context from verified external sources with real URLs.

## Limitations
Any data gaps or caveats the user should know about.""",

    agent=financial_analyst,
    tools=[pdf_reader_tool, search_tool],
    async_execution=False,
)

## Task 2: Investment Analysis
investment_analysis = Task(
    # PROMPT FIX: Original description didn't specify which ratios to calculate or
    # how to structure the output. Added concrete ratio list and output format.
    description="""Perform an investment analysis of the financial document to address: {query}

Follow these steps in order:
1. Call read_data_tool to load the document first.
2. Calculate or extract these ratios where data is available:
   - Gross margin, Operating margin, Net margin
   - EPS (GAAP and non-GAAP if present)
   - Free cash flow and operating cash flow
   - Debt-to-equity and current ratio
   - Revenue growth YoY
3. For each ratio, state whether it is a strength, concern, or neutral versus industry norms.
4. Use the search tool only to retrieve a specific industry benchmark you name explicitly 
   (e.g. "EV sector average operating margin 2025").
5. Do NOT provide buy/sell advice. Do NOT mention financial products not in the document.""",

    expected_output="""## Key Financial Ratios
| Ratio | Value | Assessment (Strength / Concern / Neutral) |
|---|---|---|
(populate from document)

## Investment Considerations
Numbered list of evidence-based points tied to specific ratios above.

## Industry Comparison (if searched)
Brief comparison to benchmarks, with source URL.

## Disclaimer
This analysis is for informational purposes only and does not constitute personalised financial advice.""",

    agent=financial_analyst,
    tools=[pdf_reader_tool, search_tool],
    async_execution=False,
)

## Task 3: Risk Assessment
risk_assessment = Task(
    # PROMPT FIX: Original description said "use VaR / stress testing" generically.
    # Replaced with a structured risk-register format that the LLM can actually fill out
    # from the document data available, rather than hallucinating framework outputs.
    description="""Conduct a risk assessment of the financial document relevant to: {query}

Follow these steps in order:
1. Call read_data_tool to load the document.
2. For each of the following risk categories, check whether the document contains 
   supporting evidence — only include a category if evidence exists:
   - Liquidity risk (cash position, current ratio, debt maturity)
   - Market / revenue risk (revenue trends, customer concentration, tariff exposure)
   - Credit / leverage risk (debt levels, interest coverage)
   - Operational risk (production issues, restructuring charges, supply chain)
3. For each identified risk:
   a. State the specific metric or statement that evidences it.
   b. Rate severity: High (could impair operations), Medium (warrants monitoring), Low (minor).
   c. Propose one concrete, actionable mitigation strategy.
4. Do NOT list risks that are not evidenced in the document.""",

    expected_output="""## Risk Register
| Risk Category | Evidence from Document | Severity | Mitigation Strategy |
|---|---|---|---|
(one row per identified risk)

## Summary
2–3 sentence overall risk profile based on the register above.

## Disclaimer
Consult a certified financial advisor before making any investment or business decisions.""",

    agent=financial_analyst,
    tools=[pdf_reader_tool],
    async_execution=False,
)

## Task 4: Document Verification
verification = Task(
    # PROMPT FIX: Original description was vague about what "indicators" to look for.
    # Rewritten with an explicit checklist so the verifier agent doesn't over-think it.
    description="""Verify whether the uploaded file is a legitimate financial document for query: {query}

Follow these steps:
1. Call read_data_tool to read the file.
2. Check for the presence of AT LEAST TWO of the following financial document indicators:
   - Income statement (revenue, cost of revenues, net income)
   - Balance sheet (assets, liabilities, equity)
   - Cash flow statement (operating / investing / financing activities)
   - Earnings per share (EPS) or financial ratio tables
   - Audit notes or regulatory filing references (e.g. 10-K, 10-Q, SEC)
3. If TWO or more indicators are found → output PASS.
4. If fewer than two indicators are found → output FAIL and stop; 
   do not attempt any financial analysis.
5. Report the exact file path passed to the tool.""",

    expected_output="""## Verification Result: [PASS / FAIL]

**Document Type:** (e.g. Quarterly Earnings Report, Annual Report 10-K, Non-financial file)
**File Path:** (exact path used)
**Indicators Found:**
- (list each indicator detected)

**Proceed with analysis:** Yes / No

*(If FAIL): This file does not meet the minimum criteria for financial document analysis. 
Please upload a valid financial report.*""",

    agent=verifier,
    tools=[pdf_reader_tool],
    async_execution=False,
)