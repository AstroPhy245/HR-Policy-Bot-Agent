# 🏢 HR Policy Bot

A production-ready 24/7 HR Assistant powered by LangGraph RAG. Built as the Capstone Project for the Agentic AI Hands-On Course 2026.

## 🎯 Problem Statement
HR teams spend a disproportionate amount of time answering routine policy questions about leave, payroll, and benefits. General-purpose AI chatbots frequently fabricate policy details, creating compliance risks. This HR Policy Bot solves this by providing a grounded, faithful assistant that answers *only* from the company's HR handbook, utilizes a Date/Time tool for deadline calculations, and seamlessly redirects complex queries to human HR representatives.

## ✨ Core Capabilities
1. **LangGraph StateGraph Architecture:** An 8-node modular graph separating routing, retrieval, evaluation, and tool execution.
2. **ChromaDB RAG:** Semantic retrieval using `all-MiniLM-L6-v2` embeddings over 12 specialized HR policy documents.
3. **Self-Correcting Eval Loop:** The agent evaluates its own faithfulness (0.0 to 1.0) and automatically retries with a stricter grounding prompt if the score falls below 0.7.
4. **Date/Time Tool:** A Python `datetime` tool integrated to answer time-sensitive HR questions (e.g., "What is today's date?", "Days remaining in the month").
5. **Employee Personalization:** The memory node extracts the employee's name from natural conversation to personalize subsequent responses.
6. **Streamlit Deployment:** A professional, browser-based corporate chat interface featuring faithfulness metrics and conversation memory.

## 🛠️ Tech Stack
* **LLM:** Groq (LLAMA 3.3 70B Versatile)
* **Framework:** LangGraph (StateGraph, Memory Saver) & LangChain
* **Vector Database:** ChromaDB (In-memory)
* **Embeddings:** SentenceTransformers (`all-MiniLM-L6-v2`)
* **Frontend UI:** Streamlit

## 📊 Evaluation Metrics
The agent was rigorously tested using manual LLM-based RAGAS-style scoring:
* **Faithfulness:** 0.918
* **Answer Relevance:** 0.884
* **Red-Team Testing:** Successfully corrected false premise injections (e.g., infinite leave carry-forward) and refused out-of-scope actions (e.g., booking flights).

---
*Developed by Priyadarshini Lodh (ECS, Roll: 2330324) for the Agentic AI Hands-On Course 2026 at KIIT DU.*
