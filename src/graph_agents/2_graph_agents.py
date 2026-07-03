import os
import json
from crewai import Agent, Task, Crew, Process, LLM

os.environ["OPENAI_API_KEY"] = "NA"
local_llm = LLM(model="ollama/llama3.2", base_url="http://localhost:11434", temperature=0.2)

def run_expert_analysis(graph_json_path):
    # Load the Spatial Graph
    with open(graph_json_path, 'r') as f:
        graph_data = json.dumps(json.load(f), indent=2)
        
    os.makedirs("expert_outputs", exist_ok=True)
    
    # 1. Define Agents
    researcher = Agent(
        role="Lead Research Analyst",
        goal="Analyze the Knowledge Graph to extract the core thesis and threat model.",
        backstory="You are an expert at traversing spatial data to find the root problems in AI literature.",
        llm=local_llm
    )
    
    architect = Agent(
        role="Systems Implementation Engineer",
        goal="Analyze the Knowledge Graph to determine computational requirements.",
        backstory="You design deployment pipelines based on structural logic graphs.",
        llm=local_llm
    )
    
    # 2. Define Tasks
    task1 = Task(
        description=f"Analyze this Spatial Knowledge Graph:\n{graph_data}\n\nIdentify the core thesis and threats. Output ONLY valid JSON with keys: 'thesis', 'key_nodes', 'threat_model'.",
        expected_output="Valid JSON object.",
        agent=researcher,
        async_execution=True, # <-- Fires in the background
        output_file="expert_outputs/researcher.json" 
    )
    
    task2 = Task(
        description=f"Analyze this Spatial Knowledge Graph:\n{graph_data}\n\nDetermine the implementation strategy based on the node relationships. Output ONLY valid JSON with keys: 'architecture', 'bottlenecks', 'deployment_steps'.",
        expected_output="Valid JSON object.",
        agent=architect,
        async_execution=False, # <-- MUST BE FALSE. Acts as the anchor so the script doesn't close prematurely.
        output_file="expert_outputs/architect.json"
    )

    # 3. Execute
    print("Executing Graph-Driven Expert Analysis...")
    crew = Crew(
        agents=[researcher, architect], 
        tasks=[task1, task2], 
        process=Process.sequential 
    )
    
    crew.kickoff()
    print("Expert analyses saved to 'expert_outputs/' directory.")

if __name__ == "__main__":
    run_expert_analysis("paper_graph.json")