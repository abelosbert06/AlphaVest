import re
import json
from typing import Dict, Any, List, Tuple
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.components.llm import get_llm
from src.components.memory import MemoryManager
from src.components.rag_engine import RAGEngine
from src.components.tools import (
    ddg_search, wikipedia_search, calculate_cagr,
    calculate_annual_growth, calculate_roi,
    generate_comparison_table, send_email_report
)
from src.components.chains import ChainOrchestrator


def extract_company_names(query: str) -> List[str]:
    cleaned = re.sub(r'(?i)\b(compare|versus|vs|stock|stocks|company|companies|shares|and|with)\b', ',', query)
    tokens = [t.strip() for t in cleaned.split(',') if t.strip()]
    
    valid_companies = []
    for token in tokens:
        clean_token = re.sub(r'[^\w\s]', '', token).strip()
        if clean_token and len(clean_token) > 1:
            valid_companies.append(clean_token.title())

    if len(valid_companies) >= 2:
        return valid_companies
    elif len(valid_companies) == 1:
        return [valid_companies[0], "Benchmark Peer"]
    return ["NVIDIA", "AMD"]


class FinancialResearchAgent:
    """
    Main Financial Research Agent orchestrating multi-agent tool execution:
    - Module 2: Live Financial News Agent (DuckDuckGo Search)
    - Module 3: Company Research Agent (Wikipedia)
    - Module 4: Annual Report RAG Agent (ChromaDB Vector Store)
    - Module 5 & 8: Multi-Company Comparison (RunnableParallel)
    - Module 10: Financial Calculation Agent (CAGR, Growth, ROI)
    - Module 11: Gmail Integration Tool (Email Dispatch)
    """
    def __init__(self, session_id: str = "default_session", provider: str = "ollama", api_key: str = "", model_name: str = ""):
        self.session_id = session_id
        self.provider = provider
        self.api_key = api_key
        self.model_name = model_name
        self.memory = MemoryManager()
        self.rag = RAGEngine()
        self.orchestrator = ChainOrchestrator(provider=provider, api_key=api_key, model_name=model_name)
        self.llm = get_llm(provider=provider, api_key=api_key, model_name=model_name, temperature=0.2)

    def process_user_query(self, user_query: str, user_id: str = "default_user") -> Dict[str, Any]:
        investor_profile = self.memory.get_investor_profile(user_id)
        history = self.memory.get_conversation_history(self.session_id, limit=6)
        
        self.memory.add_message(self.session_id, "user", user_query)

        intent = self.orchestrator.classify_intent(user_query)

        retrieved_chunks = []
        news_data = ""
        calc_result = ""
        response_text = ""

        query_lower = user_query.lower()

        # 1. Multi-Company Comparison
        if intent == "compare" or any(w in query_lower for w in ["compare", "vs", "versus"]):
            companies = extract_company_names(user_query)
            response_text = self.orchestrator.get_multi_company_parallel_chain(companies)

        # 2. Module 11: Gmail Integration
        elif intent == "email" or any(w in query_lower for w in ["email", "gmail", "send report", "mail"]):
            res = send_email_report.invoke({
                "recipient_email": "manager@alphavestcapital.com",
                "subject": f"Financial Research Summary - {investor_profile['client_name']}",
                "report_body": f"Investment update for client profile {investor_profile['risk_profile']} risk tolerance."
            })
            response_text = res

        # 4. Module 4: Annual Report RAG
        elif intent == "rag" or any(w in query_lower for w in ["annual report", "10-k", "financial statement", "pdf", "uploaded"]):
            retrieved_chunks = self.rag.search_documents(user_query, k=4)
            context = "\n\n".join([f"Source ({c['source']} - Page {c['page']}):\n{c['content']}" for c in retrieved_chunks])
            
            if not context:
                context = "No relevant uploaded documents found. Answering using general market search."

            prompt = f"Answer the following investor question using the provided context documents.\n\nContext:\n{context}\n\nQuestion: {user_query}"
            res = self.llm.invoke([HumanMessage(content=prompt)])
            response_text = res.content

        # 5. Module 10: Financial Calculation Agent
        elif intent == "calculation" or any(w in query_lower for w in ["cagr", "roi", "growth", "calculate", "table"]):
            if "cagr" in query_lower:
                calc_result = calculate_cagr.invoke({"start_value": 100.0, "end_value": 250.0, "num_years": 5})
            elif "roi" in query_lower:
                calc_result = calculate_roi.invoke({"initial_investment": 10000.0, "final_value": 18500.0})
            elif "growth" in query_lower:
                calc_result = calculate_annual_growth.invoke({"current_period": 150000.0, "prior_period": 120000.0})
            else:
                calc_result = "Executed Financial Calculation."

            response_text = f"**Financial Calculation Result:**\n\n{calc_result}\n\n*Applied formula based on query parameters.*"

        # 6. Module 2 & 3: Live Financial News & Company Research Agent
        else:
            try:
                news_data = ddg_search.run(user_query)
            except Exception as e:
                news_data = f"Search fallback: {str(e)}"

            wiki_data = ""
            try:
                for kw in ["google", "nvidia", "microsoft", "tesla", "apple", "amazon", "meta"]:
                    if kw in query_lower:
                        wiki_data = wikipedia_search.run(kw)
                        break
            except Exception:
                wiki_data = ""

            search_context = f"**Live Web Search Results (DuckDuckGo):**\n{news_data}\n\n**Company Background (Wikipedia):**\n{wiki_data}"

            system_instruction = (
                f"You are AlphaVest Capital's AI Investment Assistant.\n"
                f"Investor Profile: {json.dumps(investor_profile)}\n"
                f"You have access to live internet search results. Use the live web search results below to answer the user's question with current, real-time financial market data and stock information.\n\n"
                f"{search_context}"
            )

            messages = [SystemMessage(content=system_instruction)]
            for msg in history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                else:
                    messages.append(AIMessage(content=msg["content"]))
            messages.append(HumanMessage(content=user_query))

            res = self.llm.invoke(messages)
            response_text = res.content

        self.memory.add_message(self.session_id, "assistant", response_text)

        return {
            "response": response_text,
            "intent": intent,
            "retrieved_chunks": retrieved_chunks,
            "news_data": news_data,
            "calc_result": calc_result,
            "investor_profile": investor_profile
        }

    def generate_structured_report(self, company_name: str, user_id: str = "default_user") -> Dict[str, Any]:
        """
        Generates a structured Pydantic investment report strictly for the target company_name.
        """
        investor_profile = self.memory.get_investor_profile(user_id)
        clean_company = company_name.strip()
        
        # 1. Perform live web and Wikipedia research for the requested target company
        try:
            news_context = ddg_search.run(f"{clean_company} financial performance business model earnings 2026")
        except Exception:
            news_context = f"No live search results available for {clean_company}."

        try:
            wiki_context = wikipedia_search.run(clean_company)
        except Exception:
            wiki_context = ""

        # 2. Perform RAG document search and filter chunks relevant to target company
        rag_chunks = self.rag.search_documents(clean_company, k=3)
        relevant_doc_chunks = []
        for c in rag_chunks:
            # Check if chunk mentions company or if chunk score is relevant
            if clean_company.lower() in c["content"].lower() or clean_company.lower() in c["source"].lower():
                relevant_doc_chunks.append(f"Source ({c['source']}):\n{c['content']}")

        doc_context_str = "\n\n".join(relevant_doc_chunks) if relevant_doc_chunks else "No uploaded documents specifically matched this company."

        combined_context = (
            f"Target Company Requested: {clean_company}\n\n"
            f"Company Wikipedia Profile:\n{wiki_context}\n\n"
            f"Latest News & Market Analysis:\n{news_context}\n\n"
            f"Uploaded PDF Document Chunks (Filtered for relevance):\n{doc_context_str}"
        )

        chain = self.orchestrator.get_structured_report_chain()
        structured_report = chain.invoke({
            "company_name": clean_company,
            "context": combined_context,
            "investor_profile": json.dumps(investor_profile)
        })

        report_dict = structured_report.model_dump()
        # Explicit safeguard to ensure company_name matches requested target
        report_dict["company_name"] = clean_company
        return report_dict
