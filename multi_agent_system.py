import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found. Please add it to your .env file.")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.7
)

class AgentState(TypedDict):
    user_request: str
    location: str
    duration: str
    interests: str
    research_notes: str
    itinerary: str
    budget_estimate: str
    final_report: str

# Agents:- 

def researcher_agent(state: AgentState):
    """
    Role: Destination Expert
    Responsibility: Research attractions, local gems, and cultural highlights.
    """
    print("\n[Agent 1] Researcher: Gathering local insights...")
    prompt = (
        f"You are a local travel expert for {state['location']}. "
        f"The user is interested in {state['interests']}. "
        "Provide a list of 5-7 must-visit spots, including historical sites and hidden gems. "
        "Keep the descriptions concise but engaging."
    )
    response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content="Start research.")])
    return {"research_notes": response.content}

def planner_agent(state: AgentState):
    """
    Role: Itinerary Architect
    Responsibility: Organize the research into a logical day-by-day plan.
    """
    print("[Agent 2] Planner: Designing the itinerary...")
    prompt = (
        f"You are a professional travel planner. Based on these research notes: {state['research_notes']}, "
        f"create a logical {state['duration']}-day itinerary. "
        "Group activities by proximity to minimize travel time. Provide a morning, afternoon, and evening plan for each day."
    )
    response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content="Create itinerary.")])
    return {"itinerary": response.content}

def budgeter_agent(state: AgentState):
    """
    Role: Budget Analyst
    Responsibility: Estimate costs and provide tiered options.
    """
    print("[Agent 3] Budgeter: Estimating costs...")
    prompt = (
        f"You are a travel budget consultant. Review this itinerary: {state['itinerary']}. "
        "Estimate costs for a 1-person trip (excluding international flights). "
        "Provide a breakdown for: \n"
        "1. Budget (Hostels/Street Food)\n"
        "2. Mid-range (Boutique Hotels/Local Dining)\n"
        "3. Luxury (5-star/Fine Dining)\n"
        "Include daily average spending for each tier."
    )
    response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content="Calculate budget.")])
    return {"budget_estimate": response.content}

def finalizer_agent(state: AgentState):
    """
    Role: Reviewer & Polisher
    Responsibility: Combine all inputs into a beautiful final travel guide.
    """
    print("[Agent 4] Finalizer: Polishing the final guide...")
    prompt = (
        "You are a senior travel consultant. Compile the final travel package. "
        f"Include the Destination Summary ({state['research_notes']}), "
        f"The Itinerary ({state['itinerary']}), "
        f"and the Budget Options ({state['budget_estimate']}). "
        "Format it in beautiful Markdown. Add a 'Pro Tips' section with advice on transport, "
        "local etiquette, and the best time to visit."
    )
    response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content="Generate final guide.")])
    return {"final_report": response.content}

workflow = StateGraph(AgentState)

workflow.add_node("researcher", researcher_agent)
workflow.add_node("planner", planner_agent)
workflow.add_node("budgeter", budgeter_agent)
workflow.add_node("finalizer", finalizer_agent)

# Workflow: Researcher -> Planner -> Budgeter -> Finalizer -> END
workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "planner")
workflow.add_edge("planner", "budgeter")
workflow.add_edge("budgeter", "finalizer")
workflow.add_edge("finalizer", END)

app = workflow.compile()

def main():
    """
    Handles user interaction and triggers the multi-agent system.
    """
    print("\n" + "="*50)
    print("   WORLD AI MULTI-AGENT TRAVEL PLANNER (LANGGRAPH)   ")
    print("="*50)
    
    print("\nTell us about your dream trip!")
    location = input("Destination (e.g., Kyoto, Japan): ") or "Kyoto, Japan"
    duration = input("Duration in days (e.g., 4): ") or "4"
    interests = input("Interests (e.g., architecture, hidden cafes, anime): ") or "culture and food"
    
    user_request = f"A {duration}-day trip to {location} focused on {interests}."
    initial_state = {
        "user_request": user_request,
        "location": location,
        "duration": duration,
        "interests": interests,
        "research_notes": "",
        "itinerary": "",
        "budget_estimate": "",
        "final_report": ""
    }
    
    print("\nStarting Multi-Agent Collaboration...\n")
    
    try:
        final_state = app.invoke(initial_state)
        
        print("\n" + "#"*50)
        print("   SUCCESS: YOUR PERSONALIZED TRAVEL GUIDE IS READY!")
        print("#"*50 + "\n")
        
        print(final_state['final_report'])
        filename = f"{location.replace(',', '').replace(' ', '_')}_Travel_Guide.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(final_state['final_report'])
        
        print(f"\nTravel guide successfully saved to: {filename}")
        
    except Exception as e:
        print(f"Error occurred during the workflow: {e}")

if __name__ == "__main__":
    main()
