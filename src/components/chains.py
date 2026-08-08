import re
import json
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnableBranch
from src.components.llm import get_llm
from src.schemas.investment_report import InvestmentReportSchema
from src.components.tools import (
    ddg_search,
    wikipedia_search,
    calculate_cagr,
    calculate_annual_growth,
    calculate_roi,
    generate_comparison_table,
    send_email_report
)


class ChainOrchestrator:
    """
    Constructs LangChain Runnable chains:
    1. Structured Investment Report Generator (Pydantic Output Parser)
    2. Multi-Company Parallel Research Chain (RunnableParallel)
    3. Intent Router
    4. Sequential Research Pipeline
    """
    def __init__(self, provider: str = "ollama", api_key: str = "", model_name: str = ""):
        self.llm = get_llm(provider=provider, api_key=api_key, model_name=model_name, temperature=0.2)
        self.pydantic_parser = PydanticOutputParser(pydantic_object=InvestmentReportSchema)

    def get_structured_report_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert Wall Street financial analyst preparing a structured investment report.\n"
                       "CRITICAL REQUIREMENT: You MUST generate the investment report strictly for the requested Target Company / Asset: '{company_name}'.\n"
                       "You MUST set 'company_name' in your JSON output to '{company_name}'.\n"
                       "If the provided context contains documents belonging to a different, unrelated company, IGNORE the unrelated company documents and prepare your report strictly on '{company_name}' using live news and market data.\n\n"
                       "Format your response as valid JSON matching the specified schema.\n"
                       "{format_instructions}"),
            ("human", "Target Company / Asset: {company_name}\n\nContext Information:\n{context}\n\nInvestor Profile & Preferences:\n{investor_profile}")
        ])
        
        return prompt.partial(format_instructions=self.pydantic_parser.get_format_instructions()) | self.llm | self.pydantic_parser

    def research_single_company(self, company_name: str) -> str:
        if not isinstance(company_name, str) or not company_name.strip():
            return "Invalid company name specified."

        clean_name = company_name.strip()
        try:
            news_res = ddg_search.run(f"{clean_name} stock news earnings 2026")
        except Exception:
            news_res = f"Could not retrieve news for {clean_name}."

        try:
            wiki_res = wikipedia_search.run(clean_name)
        except Exception:
            wiki_res = f"No Wikipedia article found for {clean_name}."

        return f"### {clean_name}\n**Market News:** {news_res}\n\n**Company Background:** {wiki_res}"

    def get_multi_company_parallel_chain(self, companies: List[str]) -> str:
        if not companies:
            companies = ["NVIDIA", "AMD"]

        runnables = {}
        for comp in companies:
            c_name = str(comp).strip()
            if c_name:
                runnables[c_name] = RunnableLambda(lambda _x, name=c_name: self.research_single_company(name))

        parallel_chain = RunnableParallel(**runnables)
        results = parallel_chain.invoke({})
        
        merged_research = ""
        for comp_name, comp_info in results.items():
            merged_research += f"\n---\nCompany: {comp_name}\n{comp_info}\n"

        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a senior financial analyst comparing multiple companies for an investor.\n"
                       "Analyze the research data below for the target companies and generate a comprehensive comparison report.\n"
                       "You MUST include:\n"
                       "1. A side-by-side Markdown Comparison Table (covering Industry, Key Strengths, Recent Developments, Risk Level, and Investment Rating).\n"
                       "2. Detailed comparative analysis for each company.\n"
                       "3. Clear final verdict on which company offers better risk-adjusted potential."),
            ("human", "Companies under comparison: {companies_list}\n\nGathered Research:\n{merged_research}")
        ])

        synthesis_chain = synthesis_prompt | self.llm | StrOutputParser()
        comparison_report = synthesis_chain.invoke({
            "companies_list": ", ".join(results.keys()),
            "merged_research": merged_research
        })

        return f"## Multi-Company Comparative Analysis ({', '.join(results.keys())})\n\n{comparison_report}"

    def classify_intent(self, query: str) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Classify the following user request into exactly one category: "
                       "'news', 'rag', 'compare', 'calculation', 'email', or 'general'. "
                       "Output ONLY the category name in lowercase with no punctuation."),
            ("human", "{query}")
        ])
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"query": query}).strip().lower()
        return result

    def get_sequential_pipeline_chain(self):
        summary_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a senior investment manager summarizing detailed research into a concise email draft for a client."),
            ("human", "Client Profile: {investor_profile}\n\nReport Content:\n{report_content}\n\nDraft a clear, professional email summary.")
        ])
        return summary_prompt | self.llm | StrOutputParser()
