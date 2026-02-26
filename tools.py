import os
from dotenv import load_dotenv
from crewai.tools import BaseTool
from crewai_tools import SerperDevTool 
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

#Search Tool
search_tool = SerperDevTool()

#PDF Reader Tool (Deterministic Fix)
class FinancialDocumentTool(BaseTool):
    name: str = "read_data_tool"
    description: str = "Readand cleans text from a financial PDF report from a path."

    def _run(self, path: str = 'data/sample.pdf') -> str:
        try:
            loader = PyPDFLoader(file_path=path)
            docs = loader.load()
            return "\n".join([doc.page_content.replace("\n\n","\n") for doc in docs])
        except Exception as e:
            return f"Error reading PDF: {str(e)}"