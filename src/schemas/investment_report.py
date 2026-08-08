from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field, field_validator


class FinancialMetrics(BaseModel):
    revenue_growth: Optional[str] = Field(None, description="Annual or quarterly revenue growth")
    net_income: Optional[str] = Field(None, description="Net income or profit metrics")
    cagr: Optional[str] = Field(None, description="Compound Annual Growth Rate if calculated")
    roi: Optional[str] = Field(None, description="Return on Investment if calculated")
    key_ratios: Dict[str, Any] = Field(default_factory=dict, description="Key financial ratios")

    @field_validator("key_ratios", mode="before")
    @classmethod
    def clean_key_ratios(cls, v):
        if isinstance(v, dict):
            return {k: (str(val) if val is not None else "N/A") for k, val in v.items()}
        return v or {}


class InvestmentReportSchema(BaseModel):
    company_name: str = Field(..., description="Target company or asset name")
    company_overview: str = Field(..., description="High-level business overview")
    industry_analysis: str = Field(..., description="Industry trends and market landscape")
    business_model: str = Field(..., description="Revenue generation and operational business model")
    latest_news_summary: List[str] = Field(default_factory=list, description="Key recent developments and news items")
    strengths: List[str] = Field(default_factory=list, description="Competitive advantages and strengths")
    weaknesses: List[str] = Field(default_factory=list, description="Operational or market weaknesses")
    financial_highlights: FinancialMetrics = Field(default_factory=FinancialMetrics, description="Financial performance metrics")
    growth_opportunities: List[str] = Field(default_factory=list, description="Future growth vectors and opportunities")
    potential_risks: List[str] = Field(default_factory=list, description="Key investment and market risks")
    investment_summary_and_recommendation: str = Field(..., description="Final synthesis and investment thesis/recommendation")
