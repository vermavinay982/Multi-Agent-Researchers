import os
import json
import argparse
import fitz  # PyMuPDF
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from crewai import Agent, Task, Crew, Process, LLM

# Prevent CrewAI API crashes and forcefully set the Ollama Context Window
os.environ["OPENAI_API_KEY"] = "NA"
os.environ["OLLAMA_NUM_CTX"] = "32000" 

# 1. Configure the Local Ollama LLM
local_llm = LLM(
    model="ollama/llama3.2", 
    base_url="http://localhost:11434",
    temperature=0.7,
    max_tokens=3000
)

# 2. PDF Formatting Helpers
def sanitize_and_format_text(text):
    if not text:
        return ""
    return text.encode('latin-1', 'replace').decode('latin-1')

def write_formatted_paragraph(pdf, para, current_color):
    """Custom parser to handle headers and persistent colors."""
    pdf.set_text_color(*current_color)
    
    if para.startswith('### '):
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.multi_cell(0, 6, text=sanitize_and_format_text(para[4:]), markdown=True)
    elif para.startswith('## '):
        pdf.set_font("Helvetica", style="B", size=14)
        pdf.multi_cell(0, 7, text=sanitize_and_format_text(para[3:]), markdown=True)
    elif para.startswith('# '):
        pdf.set_font("Helvetica", style="B", size=16)
        pdf.multi_cell(0, 8, text=sanitize_and_format_text(para[2:]), markdown=True)
    else:
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, text=sanitize_and_format_text(para), markdown=True)
    
    pdf.ln(2) # Space between paragraphs

def create_individual_pdf(text, filename, title):
    pdf = FPDF()
    pdf.add_page()
    
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(0, 10, text=title, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.ln(5)
    
    paragraphs = text.split('\n')
    for para in paragraphs:
        para = para.strip()
        if para:
            write_formatted_paragraph(pdf, para, (0, 0, 0)) # Black for individual PDFs
            
    pdf.output(filename)
    print(f"Saved: {filename}")

def create_combined_color_pdf(outputs_dict, colors_dict, filename):
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Helvetica", style="B", size=18)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, text="Multidisciplinary Research Paper Analysis", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.ln(10)
    
    # --- 1. THE SMART SYNTHESIZER PARSER ---
    if "Synthesizer" in outputs_dict:
        pdf.set_font("Helvetica", style="B", size=15)
        pdf.cell(0, 8, text="--- Executive Summary (Synthesizer) ---", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)
        
        synth_paragraphs = outputs_dict["Synthesizer"].split('\n')
        
        # PERSISTENT COLOR STATE
        active_color = (0, 0, 0) 
        
        for para in synth_paragraphs:
            para = para.strip()
            if not para: continue
            
            # Update active color based on the latest tag
            if "[Researcher]" in para: active_color = colors_dict.get("Researcher", (0, 0, 0))
            elif "[Cognitive Theorist]" in para: active_color = colors_dict.get("Cognitive Theorist", (0, 0, 0))
            elif "[Robotics Specialist]" in para: active_color = colors_dict.get("Robotics Specialist", (0, 0, 0))
            elif "[Implementation Architect]" in para: active_color = colors_dict.get("Implementation Architect", (0, 0, 0))
            else:
                # If no tag, reset to black
                active_color = (0, 0, 0)
            
            write_formatted_paragraph(pdf, para, active_color)
        pdf.ln(8)
    
    # --- 2. INDIVIDUAL RAW OUTPUTS ---
    for agent_name, text_content in outputs_dict.items():
        if agent_name == "Synthesizer": continue 
            
        color = colors_dict.get(agent_name, (0, 0, 0))
        pdf.set_font("Helvetica", style="B", size=15)
        pdf.set_text_color(*color) 
        pdf.cell(0, 8, text=f"--- {agent_name} Raw Analysis ---", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)
        
        paragraphs = text_content.split('\n')
        for para in paragraphs:
            para = para.strip()
            if para:
                write_formatted_paragraph(pdf, para, color)
        pdf.ln(8)
        
    pdf.output(filename)
    print(f"Saved combined agentic report: {filename}")

# 3. Text Extraction Helper
def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text() + "\n"
            
        ref_index = max(text.rfind("\nReferences\n"), text.rfind("\nREFERENCES\n"), text.rfind("\nBibliography\n"))
        if ref_index != -1:
            print(f"[*] Found Bibliography at character {ref_index}. Chopping off citations!")
            text = text[:ref_index] 
            
    except Exception as e:
        print(f"Error reading PDF: {e}")
    return text

# 4. Orchestrate Dynamic Crew Execution
def run_dynamic_analysis(config_path, pdf_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
        
    print(f"Extracting text from {pdf_path}...")
    paper_content = extract_text_from_pdf(pdf_path)
    
    if not paper_content.strip():
        print("Error: Could not extract text from the PDF. Exiting.")
        return

    agents_list = []
    tasks_list = []
    agent_names = []
    colors_dict = {}

    print("Building dynamic crew from JSON configuration...")
    
    for agent_data in config['agents']:
        name = agent_data['name']
        agent_names.append(name)
        colors_dict[name] = tuple(agent_data['color'])
        
        agent = Agent(
            role=agent_data['role'],
            goal=agent_data['goal'],
            backstory=agent_data['backstory'],
            verbose=True,
            allow_delegation=False,
            llm=local_llm
        )
        agents_list.append(agent)
        
        task_desc = agent_data['task_description'].replace("{paper_content}", paper_content)
        
        task = Task(
            description=task_desc,
            expected_output=agent_data['expected_output'],
            agent=agent
        )
        tasks_list.append(task)
    # print(colors_dict)
    # exit()
    crew = Crew(
        agents=agents_list,
        tasks=tasks_list,
        process=Process.sequential, 
        verbose=True
    )
    
    print("\nStarting the local multi-agent paper analysis...\n")
    crew.kickoff()
    
    results = {}
    for name, task in zip(agent_names, tasks_list):
        results[name] = task.output.raw
        
    print("\nGenerating PDF Reports...")
    
    pdf_name = os.path.basename(pdf_path)
    os.makedirs(pdf_name, exist_ok=True)
    for index, name in enumerate(agent_names):
        filename = f"{pdf_name}/{index + 1}_{name}_Analysis.pdf"
        create_individual_pdf(results[name], filename, f"{name} Analysis")
        
    create_combined_color_pdf(results, colors_dict, "Final_Combined_Color_Report.pdf")
    print("Analysis complete. All PDFs generated.")

# --- RUN THE SYSTEM ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a dynamic multi-agent analysis on a PDF.")
    parser.add_argument("--config", required=True, help="Path to the JSON configuration file")
    parser.add_argument("--pdf", required=True, help="Path to the target PDF file")
    args = parser.parse_args()
    
    run_dynamic_analysis(args.config, args.pdf)