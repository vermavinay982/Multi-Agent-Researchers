import os
import PyPDF2
from crewai import Agent, Task, Crew, Process, LLM

# Prevent CrewAI from crashing if looking for an OpenAI key
os.environ["OPENAI_API_KEY"] = "NA"

# 1. Configure the Local Ollama LLM
local_llm = LLM(
    model="ollama/llama3.2", # Ensure this matches your local model tag
    base_url="http://localhost:11434",
    temperature=0.7
)

# 2. Define Your Expert Agents
researcher_agent = Agent(
    role="Lead Research Analyst",
    goal="Extract the core thesis, the primary problem being solved, and the underlying motivation (the 'why') of the paper.",
    backstory="You are an expert at deconstructing complex academic literature. Your primary focus is cutting through jargon to find the root problem the authors are addressing and the fundamental motivation behind their work.",
    verbose=True,
    allow_delegation=False,
    llm=local_llm
)

biologist_agent = Agent(
    role="Chief Biological Scientist",
    goal="Evaluate the implications of the research on biological sciences, ecosystems, and living organisms.",
    backstory="You are a veteran biologist. You look at multidisciplinary research and immediately map its effects to the natural world, human physiology, ecology, and the broader biological sciences.",
    verbose=True,
    allow_delegation=False,
    llm=local_llm
)

engineer_agent = Agent(
    role="Systems Implementation Engineer",
    goal="Determine the practical methodologies, technical architecture, and steps required to implement the proposed solutions.",
    backstory="You are a highly pragmatic engineer. You don't care about theory; you care about execution. You analyze research to figure out how to build, implement, and scale the proposed concepts in the real world.",
    verbose=True,
    allow_delegation=False,
    llm=local_llm
)

historian_agent = Agent(
    role="Science Historian",
    goal="Contextualize the research with historical precedents and synthesize the final multidisciplinary report.",
    backstory="You are a renowned historian of science and technology. You excel at drawing parallels between modern breakthroughs and past historical events or technological iterations.",
    verbose=True,
    allow_delegation=False,
    llm=local_llm
)

# 3. Define Distinct Tasks for Each Agent
def run_paper_analysis(paper_content):
    
    research_task = Task(
        description=f"Analyze the following research paper text and extract the 'why'. Identify the core thesis, the exact problem it aims to solve, and the motivation of the authors.\n\nPaper Text:\n{paper_content[:15000]}", # Truncated to prevent context window overflow
        expected_output="A concise summary of the paper's core thesis, problem statement, and underlying motivation.",
        agent=researcher_agent
    )

    biology_task = Task(
        description=f"Review the Researcher's analysis and the original paper text. Evaluate the impact of this research on biological science and the natural world.",
        expected_output="An analysis detailing the biological, ecological, or physiological implications of the solution.",
        agent=biologist_agent
    )

    engineering_task = Task(
        description=f"Review the previous analyses. Determine the practical ways to implement the solution proposed in the paper. What is the technical methodology or physical architecture required?",
        expected_output="A pragmatic breakdown of how to implement, build, or deploy the solution in the real world.",
        agent=engineer_agent
    )

    history_task = Task(
        description=f"Review all previous analyses. Find historical precedents where similar problems were tackled or similar technologies were proposed. Finally, synthesize all four perspectives (Research, Biology, Engineering, History) into a single, comprehensive final report.",
        expected_output="A final structured report featuring the 'why', biological impact, engineering implementation, historical context, and a synthesized conclusion.",
        agent=historian_agent
    )

    # 4. Orchestrate the Crew (Assembly Line)
    crew = Crew(
        agents=[researcher_agent, biologist_agent, engineer_agent, historian_agent],
        tasks=[research_task, biology_task, engineering_task, history_task], 
        process=Process.sequential, 
        verbose=True
    )
    
    return crew.kickoff()

# Helper function to read the PDF
def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
    return text

# --- RUN THE SYSTEM ---
if __name__ == "__main__":
    # Ensure this points to the actual location of your PDF
    target_pdf_path = "attack_cv_1912.01667v3.pdf" 
    
    print(f"Extracting text from {target_pdf_path}...")
    extracted_paper_text = extract_text_from_pdf(target_pdf_path)
    
    if extracted_paper_text.strip():
        print("Starting the local multi-agent paper analysis...\n")
        final_report = run_paper_analysis(extracted_paper_text)
        
        print("\n" + "="*50 + "\nFINAL SYNTHESIZED REPORT:\n" + "="*50 + "\n")
        print(final_report)
    else:
        print("Could not extract text from the PDF. Please check the file path.")