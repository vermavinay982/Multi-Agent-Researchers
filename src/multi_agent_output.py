import os
import PyPDF2
from fpdf import FPDF
from crewai import Agent, Task, Crew, Process, LLM
from fpdf.enums import XPos, YPos
import fitz # PyMuPDF


# Prevent CrewAI from crashing if looking for an OpenAI key
os.environ["OPENAI_API_KEY"] = "NA"

# 1. Configure the Local Ollama LLM
# Note: Since you are passing the full paper, you may need to increase Ollama's 
# context window if the paper is very long. You can pass num_ctx in the LLM config.
local_llm = LLM(
    model="ollama/llama3.2", 
    base_url="http://localhost:11434",
    temperature=0.7,
    # Uncomment and adjust below if your model cuts off long PDFs
    max_tokens=8000, 
    # num_ctx=16000 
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

import re
from fpdf import FPDF
from fpdf.enums import XPos, YPos

def sanitize_and_format_text(text):
    """Cleans unicode and preps text for FPDF Markdown rendering."""
    if not text:
        return ""
    # Remove unsupported characters
    text = text.encode('latin-1', 'replace').decode('latin-1')
    text.replace("","")
    return text

def create_individual_pdf(text, filename, title):
    """Saves a single agent's output to a PDF with rich text formatting."""
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.cell(0, 10, text=title, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.ln(5)
    
    # Body
    pdf.set_font("Helvetica", size=11)
    clean_text = sanitize_and_format_text(text)
    
    # Enable markdown=True to automatically parse **bold** and *italics*
    pdf.multi_cell(0, 6, text=clean_text, markdown=True)
    
    pdf.output(filename)
    print(f"Saved: {filename}")

def create_combined_color_pdf(outputs_dict, filename):
    """Saves all outputs into one PDF, color-coded and formatted."""
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(0, 10, text="Multidisciplinary Research Paper Analysis", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.ln(10)
    
    colors = {
        "Researcher": (0, 0, 200),
        "Biologist": (0, 150, 0),
        "Engineer": (200, 100, 0),
        "Historian": (128, 0, 128)
    }
    
    for agent_name, text_content in outputs_dict.items():
        # Section Header (Color applies to this cell)
        pdf.set_font("Helvetica", style="B", size=13)
        pdf.set_text_color(*colors.get(agent_name, (0,0,0))) 
        pdf.cell(0, 8, text=f"--- {agent_name} Analysis ---", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)
        
        # Section Body (Reset color to match header, but apply markdown)
        pdf.set_font("Helvetica", size=11)
        clean_text = sanitize_and_format_text(text_content)
        
        # markdown=True parses the double asterisks natively!
        pdf.multi_cell(0, 6, text=clean_text, markdown=True)
        pdf.ln(8)
        
    pdf.output(filename)
    print(f"Saved combined colored report: {filename}")


# 4. Orchestrate the Tasks and Execution
def run_paper_analysis(paper_content):
    
    # Full text is now passed instead of slicing it
    research_task = Task(
        description=f"Analyze the entire research paper text and extract the 'why'. Identify the core thesis, the exact problem it aims to solve, and the motivation of the authors.\n\nPaper Text:\n{paper_content}",
        expected_output="A comprehensive breakdown of the paper's core thesis, problem statement, and underlying motivation.",
        agent=researcher_agent
    )

    biology_task = Task(
        description=f"Review the original paper text. Evaluate the impact of this research on biological science, ecosystems, and the natural world.",
        expected_output="An analysis detailing the biological, ecological, or physiological implications of the solution.",
        agent=biologist_agent
    )

    engineering_task = Task(
        description=f"Review the paper text. Determine the practical ways to implement the solution proposed in the paper. What is the technical methodology or physical architecture required?",
        expected_output="A pragmatic breakdown of how to implement, build, or deploy the solution in the real world.",
        agent=engineer_agent
    )

    history_task = Task(
        description=f"Review the paper text. Find historical precedents where similar problems were tackled or similar technologies were proposed. Contextualize this breakthrough.",
        expected_output="An analysis of historical parallels and historical context for the current research.",
        agent=historian_agent
    )

    crew = Crew(
        agents=[researcher_agent, biologist_agent, engineer_agent, historian_agent],
        tasks=[research_task, biology_task, engineering_task, history_task], 
        # Using hierarchical or sequential; sequential means they run one by one.
        process=Process.sequential, 
        verbose=True
    )
    
    crew.kickoff()
    
    # Extract the raw output strings from each task after completion
    results = {
        "Researcher": research_task.output.raw,
        "Biologist": biology_task.output.raw,
        "Engineer": engineering_task.output.raw,
        "Historian": history_task.output.raw
    }
    
    return results



def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        # Open the PDF using PyMuPDF
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
    
    # Optional: Chop off the last 15% of the text to blindly remove citations
    # text_length = len(text)
    # return text[:int(text_length * 0.85)] 
    
    return text

# Helper function to read the PDF
def extract_text_from_pdf_text(pdf_path):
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
    target_pdf_path = "attack_cv_1912.01667v3.pdf" 
    # target_pdf_path = "sample_research_paper.pdf" 
    
    print(f"Extracting text from {target_pdf_path}...")
    extracted_paper_text = extract_text_from_pdf(target_pdf_path)
    
    if extracted_paper_text.strip():
        print("Starting the local multi-agent paper analysis...\n")
        
        # Get the dictionary of individual outputs
        agent_outputs = run_paper_analysis(extracted_paper_text)
        
        print("\nGenerating PDF Reports...")
        # Save individual PDFs
        create_individual_pdf(agent_outputs["Researcher"], "1_Researcher_Analysis.pdf", "Researcher Analysis")
        create_individual_pdf(agent_outputs["Biologist"], "2_Biologist_Analysis.pdf", "Biologist Analysis")
        create_individual_pdf(agent_outputs["Engineer"], "3_Engineer_Analysis.pdf", "Engineer Analysis")
        create_individual_pdf(agent_outputs["Historian"], "4_Historian_Analysis.pdf", "Historian Analysis")
        
        # Save the combined, color-coded PDF
        create_combined_color_pdf(agent_outputs, "5_Combined_Color_Report.pdf")
        
        print("Analysis complete. All PDFs have been generated in your current directory.")
    else:
        print("Could not extract text from the PDF. Please check the file path.")