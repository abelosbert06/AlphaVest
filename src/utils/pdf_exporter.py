import os
from typing import Dict, Any
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors


def format_report_for_email(report_data: Dict[str, Any]) -> str:
    """
    Formats a structured investment report dictionary into a clean, human-readable email string.
    """
    company = report_data.get('company_name', 'N/A')
    overview = report_data.get('company_overview', 'N/A')
    industry = report_data.get('industry_analysis', 'N/A')
    business_model = report_data.get('business_model', 'N/A')
    rec = report_data.get('investment_summary_and_recommendation', 'N/A')

    news_items = report_data.get('latest_news_summary', [])
    news_str = "\n".join([f"• {item}" for item in news_items]) if news_items else "• No recent news available."

    strengths = report_data.get('strengths', [])
    strengths_str = "\n".join([f"• {s}" for s in strengths]) if strengths else "• N/A"

    weaknesses = report_data.get('weaknesses', [])
    weaknesses_str = "\n".join([f"• {w}" for w in weaknesses]) if weaknesses else "• N/A"

    risks = report_data.get('potential_risks', [])
    risks_str = "\n".join([f"• {r}" for r in risks]) if risks else "• N/A"

    opps = report_data.get('growth_opportunities', [])
    opps_str = "\n".join([f"• {o}" for o in opps]) if opps else "• N/A"

    fin = report_data.get('financial_highlights', {})
    rev_growth = fin.get('revenue_growth', 'N/A') if isinstance(fin, dict) else 'N/A'
    net_inc = fin.get('net_income', 'N/A') if isinstance(fin, dict) else 'N/A'

    ratios_str = ""
    if isinstance(fin, dict) and isinstance(fin.get('key_ratios'), dict):
        ratios_str = "\n".join([f"  - {k}: {v}" for k, v in fin['key_ratios'].items()])

    email_body = f"""======================================================================
ALPHAVEST CAPITAL - INVESTMENT RESEARCH REPORT
Target Asset: {company}
======================================================================

1. EXECUTIVE OVERVIEW
----------------------------------------------------------------------
{overview}

2. BUSINESS MODEL & REVENUE STREAMS
----------------------------------------------------------------------
{business_model}

3. INDUSTRY & MARKET LANDSCAPE
----------------------------------------------------------------------
{industry}

4. KEY RECENT DEVELOPMENTS & NEWS
----------------------------------------------------------------------
{news_str}

5. FINANCIAL HIGHLIGHTS
----------------------------------------------------------------------
• Revenue Growth: {rev_growth}
• Net Income: {net_inc}
Key Financial Metrics & Ratios:
{ratios_str if ratios_str else '  - N/A'}

6. COMPETITIVE ADVANTAGES & STRENGTHS
----------------------------------------------------------------------
{strengths_str}

7. RISKS & WEAKNESSES
----------------------------------------------------------------------
Operational Weaknesses:
{weaknesses_str}

Investment & Market Risks:
{risks_str}

8. GROWTH OPPORTUNITIES
----------------------------------------------------------------------
{opps_str}

======================================================================
INVESTMENT SUMMARY & RECOMMENDATION
======================================================================
{rec}

----------------------------------------------------------------------
Dispatched via AlphaVest AI Investment Assistant (Module 11)
"""
    return email_body


def export_report_to_txt(report_data: Dict[str, Any], file_path: str):
    """
    Exports a structured investment report dictionary to a TXT file.
    """
    lines = [
        f"============================================================",
        f"       ALPHA VEST CAPITAL - INVESTMENT RESEARCH REPORT      ",
        f"============================================================",
        f"Target Asset / Company: {report_data.get('company_name', 'N/A')}",
        f"============================================================\n",
        f"[COMPANY OVERVIEW]\n{report_data.get('company_overview', 'N/A')}\n",
        f"[INDUSTRY ANALYSIS]\n{report_data.get('industry_analysis', 'N/A')}\n",
        f"[BUSINESS MODEL]\n{report_data.get('business_model', 'N/A')}\n",
        f"[LATEST NEWS & ANNOUNCEMENTS]"
    ]
    for news in report_data.get('latest_news_summary', []):
        lines.append(f" - {news}")
    
    lines.append("\n[STRENGTHS]")
    for s in report_data.get('strengths', []):
        lines.append(f" + {s}")

    lines.append("\n[WEAKNESSES]")
    for w in report_data.get('weaknesses', []):
        lines.append(f" - {w}")

    lines.append("\n[GROWTH OPPORTUNITIES]")
    for g in report_data.get('growth_opportunities', []):
        lines.append(f" * {g}")

    lines.append("\n[POTENTIAL RISKS]")
    for r in report_data.get('potential_risks', []):
        lines.append(f" ! {r}")

    lines.append(f"\n[INVESTMENT SUMMARY & RECOMMENDATION]\n{report_data.get('investment_summary_and_recommendation', 'N/A')}\n")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def export_report_to_pdf(report_data: Dict[str, Any], file_path: str):
    """
    Exports a structured investment report to a formatted PDF file using ReportLab.
    """
    doc = SimpleDocTemplate(file_path, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.HexColor('#1E3A8A'),
        spaceAfter=12
    )

    h2_style = ParagraphStyle(
        'H2Title',
        parent=styles['Heading2'],
        fontSize=13,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=10,
        spaceAfter=4
    )

    body_style = ParagraphStyle(
        'BodyText',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155'),
        spaceAfter=6
    )

    story = []
    story.append(Paragraph(f"AlphaVest Capital Research: {report_data.get('company_name', 'Investment Report')}", title_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Company Overview", h2_style))
    story.append(Paragraph(report_data.get('company_overview', 'N/A'), body_style))

    story.append(Paragraph("Industry Analysis", h2_style))
    story.append(Paragraph(report_data.get('industry_analysis', 'N/A'), body_style))

    story.append(Paragraph("Business Model", h2_style))
    story.append(Paragraph(report_data.get('business_model', 'N/A'), body_style))

    story.append(Paragraph("Investment Thesis & Final Recommendation", h2_style))
    story.append(Paragraph(report_data.get('investment_summary_and_recommendation', 'N/A'), body_style))

    doc.build(story)
