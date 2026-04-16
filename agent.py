import datetime
from typing import TypedDict, List
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# 1. State Design (Mandatory First Step)
# ==========================================
class CapstoneState(TypedDict):
    question:           str         # user's current question
    messages:           List[dict]  # conversation history
    route:              str         # "retrieve", "memory_only", "tool"
    retrieved:          str         # ChromaDB context chunks
    sources:            List[str]   # source topic names
    tool_result:        str         # output from date/time tool
    answer:             str         # final LLM response
    faithfulness:       float       # eval score 0.0–1.0
    eval_retries:       int         # safety valve counter
    employee_name:      str         # domain-specific: extracted employee name

# ==========================================
# 2. Agent Builder Function
# ==========================================
def create_hr_agent(llm, collection, embedder):
    """
    Builds and compiles the LangGraph agent for the HR Policy Bot.
    Requires the initialized LLM, ChromaDB collection, and embedder.
    """
    FAITHFULNESS_THRESHOLD = 0.7
    MAX_EVAL_RETRIES = 2

    # --- Node 1: Memory ---
    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        # Extract employee name if mentioned
        name = state.get("employee_name", "")
        q = state["question"].lower()
        if "my name is" in q:
            try:
                name = state["question"].split("my name is")[-1].strip().split()[0].capitalize()
            except Exception:
                pass
        return {"messages": msgs, "employee_name": name}

    # --- Node 2: Router ---
    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        messages = state.get("messages", [])
        recent = "; ".join(f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]) or "none"

        prompt = f"""You are a routing assistant for a company HR Policy Bot.

Available options:
- retrieve: search the HR knowledge base for policy information about leave, payroll, benefits, onboarding, code of conduct, etc.
- memory_only: answer from conversation history only (e.g. 'what did you just say?', 'repeat that', 'say it again').
- tool: use the date tool ONLY when the user asks about today's date, current time, deadlines relative to today, or how many days until something.

Recent conversation: {recent}
Current question: {question}

Reply with ONLY one word: retrieve / memory_only / tool"""

        response = llm.invoke(prompt)
        decision = response.content.strip().lower()

        if "memory" in decision:   decision = "memory_only"
        elif "tool" in decision:   decision = "tool"
        else:                      decision = "retrieve"

        return {"route": decision}

    # --- Node 3: Retrieval ---
    def retrieval_node(state: CapstoneState) -> dict:
        q_emb   = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks  = results["documents"][0]
        topics  = [m["topic"] for m in results["metadatas"][0]]
        context = "\n\n---\n\n".join(f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks)))
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    # --- Node 4: Tool (Date/Time) ---
    def tool_node(state: CapstoneState) -> dict:
        """Returns today's date and useful HR-relevant date calculations."""
        try:
            today     = datetime.date.today()
            weekday   = today.strftime("%A")
            month_end = datetime.date(today.year, today.month + 1, 1) - datetime.timedelta(days=1) \
                        if today.month < 12 else datetime.date(today.year, 12, 31)
            days_left = (month_end - today).days

            tool_result = (
                f"Today's date is {today.strftime('%B %d, %Y')} ({weekday}). "
                f"There are {days_left} days remaining in this month ({month_end.strftime('%B %Y')}). "
                f"Current month: {today.strftime('%B %Y')}. "
                f"Current year: {today.year}."
            )
        except Exception:
            tool_result = f"Today's date is {datetime.date.today().isoformat()}."

        return {"tool_result": tool_result}

    # --- Node 5: Answer ---
    def answer_node(state: CapstoneState) -> dict:
        question     = state["question"]
        retrieved    = state.get("retrieved", "")
        tool_result  = state.get("tool_result", "")
        messages     = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)
        emp_name     = state.get("employee_name", "")

        context_parts = []
        if retrieved:   context_parts.append(f"HR POLICY KNOWLEDGE BASE:\n{retrieved}")
        if tool_result: context_parts.append(f"DATE/TIME INFORMATION:\n{tool_result}")
        context = "\n\n".join(context_parts)

        name_greeting = f" Remember, you are speaking with {emp_name}." if emp_name else ""

        if context:
            system_content = f"""You are a professional HR Policy Assistant for employees of the company.{name_greeting}
Answer using ONLY the information provided in the context below.
Do not invent policies, numbers, percentages, or rules that are not explicitly stated in the context.
If the answer is not in the context, say clearly: "I don't have that specific policy detail in the HR handbook. Please contact the HR department directly at hr@company.com or call ext. 1001."
Be professional, empathetic, and concise. Use bullet points for multi-part answers.

{context}"""
        else:
            system_content = f"""You are a professional HR Policy Assistant.{name_greeting} Answer based on the conversation history only."""

        if eval_retries > 0:
            system_content += "\n\nIMPORTANT: Your previous answer did not meet quality standards. Answer using ONLY information explicitly stated in the context above. Do not add any outside knowledge."

        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            lc_msgs.append(HumanMessage(content=msg["content"]) if msg["role"] == "user"
                           else AIMessage(content=msg["content"]))
        lc_msgs.append(HumanMessage(content=question))

        response = llm.invoke(lc_msgs)
        return {"answer": response.content}

    # --- Node 6: Eval ---
    def eval_node(state: CapstoneState) -> dict:
        answer  = state.get("answer", "")
        context = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)

        if not context:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}

        prompt = f"""Rate faithfulness: does this answer use ONLY information from the context?
Reply with ONLY a number between 0.0 and 1.0.
1.0 = fully faithful to context. 0.5 = some information added. 0.0 = mostly hallucinated.

Context: {context}
Answer: {answer[:300]}"""

        result = llm.invoke(prompt).content.strip()
        try:
            score = float(result.split()[0].replace(",", "."))
            score = max(0.0, min(1.0, score))
        except Exception:
            score = 0.5

        return {"faithfulness": score, "eval_retries": retries + 1}

    # --- Node 7: Save ---
    def save_node(state: CapstoneState) -> dict:
        messages = state.get("messages", [])
        messages = messages + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": messages}

    # --- Routing Edges ---
    def route_decision(state: CapstoneState) -> str:
        route = state.get("route", "retrieve")
        if route == "tool":        return "tool"
        if route == "memory_only": return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        score   = state.get("faithfulness", 1.0)
        retries = state.get("eval_retries", 0)
        if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
            return "save"
        return "answer"

    # --- Graph Assembly ---
    graph = StateGraph(CapstoneState)
    graph.add_node("memory",   memory_node)
    graph.add_node("router",   router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip",     skip_retrieval_node)
    graph.add_node("tool",     tool_node)
    graph.add_node("answer",   answer_node)
    graph.add_node("eval",     eval_node)
    graph.add_node("save",     save_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")
    graph.add_conditional_edges(
        "router", route_decision,
        {"retrieve": "retrieve", "skip": "skip", "tool": "tool"}
    )
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip",     "answer")
    graph.add_edge("tool",     "answer")
    graph.add_edge("answer",   "eval")
    graph.add_conditional_edges(
        "eval", eval_decision,
        {"answer": "answer", "save": "save"}
    )
    graph.add_edge("save", END)

    app = graph.compile(checkpointer=MemorySaver())
    return app
