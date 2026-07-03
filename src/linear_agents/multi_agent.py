import os
from crewai import Agent, Task, Crew, Process, LLM

# IMPORTANT: CrewAI (via LiteLLM) often validates the presence of an OpenAI API key 
# at startup, even when using local models. Setting a dummy value prevents crashes.
os.environ["OPENAI_API_KEY"] = "NA"

# 1. Configure the Local Ollama LLM
# The prefix 'ollama/' tells the router to send the request to your local server.
# Make sure the model name matches exactly what you pulled (e.g., 'llama3.2' or 'mistral')
local_llm = LLM(
    model="ollama/llama3.2",
    base_url="http://localhost:11434",
    temperature=0.7
)

# 2. Define Your Expert Agents
math_expert = Agent(
    role="Lead Mathematician",
    goal="Analyze the logical, quantitative, and structural aspects of the problem.",
    backstory="You are a brilliant mathematician. You break down complex real-world issues into logical frameworks, equations, and statistical probabilities. You value precision and concrete data.",
    verbose=True,
    allow_delegation=False,
    llm=local_llm
)

english_expert = Agent(
    role="Linguistics and Communication Specialist",
    goal="Evaluate the narrative, framing, and communication strategy of the problem.",
    backstory="You are a master of the English language, rhetoric, and literature. You analyze how problems are framed, the semantics involved, and how the narrative impacts human understanding.",
    verbose=True,
    allow_delegation=False,
    llm=local_llm
)

social_science_expert = Agent(
    role="Sociologist and Historian",
    goal="Analyze the human, cultural, and societal impact of the problem.",
    backstory="You are a renowned social scientist. You look at problems through the lens of human behavior, societal structures, historical precedents, and cultural shifts.",
    verbose=True,
    allow_delegation=False,
    llm=local_llm
)

# 3. Define the Discussion Task
def create_discussion_task(problem_statement):
    return Task(
        description=f"""
        The team needs to thoroughly analyze and discuss the following problem:
        
        '{problem_statement}'
        
        Instructions:
        1. The Math Expert must evaluate any quantitative, structural, or logical frameworks.
        2. The English Expert must evaluate the rhetoric, framing, and communication.
        3. The Social Science Expert must evaluate the societal and human impact.
        4. The final output must synthesize all findings into a comprehensive, multi-disciplinary report.
        """,
        expected_output="A structured, multi-disciplinary analysis of the problem, featuring distinct insights from mathematics, linguistics, and sociology, ending with a synthesized conclusion.",
        agent=social_science_expert # The agent responsible for final synthesis
    )

# 3. Define Distinct Tasks for Each Agent


# 4. Orchestrate the Crew (Assembly Line)
def run_agent_discussion(my_problem):

    math_task = Task(
        description=f"Analyze the logical, structural, and quantitative frameworks of this problem: '{my_problem}'",
        expected_output="A mathematical and structural analysis of the problem.",
        agent=math_expert
    )

    english_task = Task(
        description=f"Review the mathematical analysis. Then, add an evaluation of the rhetoric, framing, linguistic, and communication aspects of the problem: '{my_problem}'",
        expected_output="An updated report containing both the math analysis and the new linguistic analysis.",
        agent=english_expert
    )

    sociology_task = Task(
        description=f"Review the previous analyses. Add your evaluation of the societal and human impact. Synthesize everything into a final multi-disciplinary report.",
        expected_output="A final structured report featuring math, linguistics, sociology insights, and a synthesized conclusion.",
        agent=social_science_expert
    )

    crew = Crew(
        agents=[math_expert, english_expert, social_science_expert],
        tasks=[math_task, english_task, sociology_task], # Passed in order
        process=Process.sequential, 
        verbose=True
    )
    
    return crew.kickoff()

# --- RUN THE SYSTEM ---
if __name__ == "__main__":
    my_problem = "The impact of algorithmic content curation on human attention spans."
    
    print("Starting the local multi-agent discussion...\n")
    final_report = run_agent_discussion(my_problem)
    
    print("\n" + "="*50 + "\nFINAL SYNTHESIZED OUTPUT:\n" + "="*50 + "\n")
    print(final_report)