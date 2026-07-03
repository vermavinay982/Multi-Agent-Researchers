import os
import json
import fitz  # PyMuPDF
import networkx as nx
from pyvis.network import Network
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
# from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import JsonOutputParser

# 1. Setup Local LLM
os.environ["OLLAMA_NUM_CTX"] = "32000"
llm = ChatOllama(model="llama3.2", base_url="http://localhost:11434", temperature=0.1, format="json") # <-- THE SILVER BULLET)

# 2. Text Extraction (with Citation Chopper)
def extract_text(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc: text += page.get_text() + "\n"
    ref_index = max(text.rfind("\nReferences\n"), text.rfind("\nREFERENCES\n"), text.rfind("\nBibliography\n"))
    return text[:ref_index] if ref_index != -1 else text

# 3. Graph Generation Prompt (MOVED SCHEMA TO THE VERY TOP)
graph_prompt = PromptTemplate(
    template="""You must output ONLY valid JSON. Use the exact schema below to extract a knowledge graph from the text.

    {{
      "nodes": [
        {{"id": "ConceptName", "type": "Algorithm", "description": "Short description"}}
      ],
      "edges": [
        {{"source": "ConceptName", "target": "OtherConcept", "relationship": "relates to"}}
      ]
    }}

    Extract the core concepts, methodologies, algorithms, and threats as 'nodes', and how they relate as 'edges' from this text:
    
    {text}
    """,
    input_variables=["text"]
)

def build_and_save_graph(pdf_path, output_json="paper_graph.json"):
    print(f"Extracting text from {pdf_path}...")
    text = extract_text(pdf_path)
    
    # [TEMPORARY FIX] Limit to the first 10,000 characters to prevent attention collapse
    # Once this works, you can remove this slice to try the full paper again.
    text = text[:11000] 
    
    print(f"Feeding {len(text)} characters to the model. Structuring graph...")
    chain = graph_prompt | llm
    
    try:
        response = chain.invoke({"text": text})
        raw_output = response.content
        
        # DEBUG: Print the first 200 characters so you can see if it's actually working
        print(f"\n--- MODEL RAW OUTPUT PREVIEW ---")
        print(f"{raw_output[:200]}...\n--------------------------------\n")
        
        graph_data = json.loads(raw_output)
        
        # Safety check to ensure it didn't just output an empty dict {}
        if not graph_data.get("nodes"):
            print("WARNING: The model output valid JSON, but it was completely empty!")
            return None
            
        with open(output_json, 'w') as f:
            json.dump(graph_data, f, indent=4)
            
        print(f"Graph successfully saved to {output_json}")
        return graph_data
        
    except json.JSONDecodeError as e:
        print(f"JSON Parsing Error. The model output invalid JSON: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

# 4. Visualization Engine
def plot_interactive_graph(json_path, output_html="graph_visualization.html"):
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    G = nx.DiGraph()
    
    # Define colors for different node types
    color_map = {"Algorithm": "#1f78b4", "Threat": "#e31a1c", "Metric": "#33a02c", "Concept": "#ff7f00"}
    
    for node in data.get("nodes", []):
        n_type = node.get("type", "Concept")
        color = color_map.get(n_type, "#999999")
        G.add_node(node["id"], title=node.get("description", ""), color=color)
        
    for edge in data.get("edges", []):
        G.add_edge(edge["source"], edge["target"], title=edge.get("relationship", ""))
        
    # Render interactive HTML network
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", directed=True)
    net.from_nx(G)
    net.save_graph(output_html)
    print(f"Interactive graph visualization saved to {output_html}. Open this in your browser!")

if __name__ == "__main__":
    # RUN PIPELINE
    target_pdf = "../../attack_cv_1912.01667v3.pdf"
    # target_pdf = "../../mamba.pdf"
    build_and_save_graph(target_pdf)
    plot_interactive_graph("paper_graph.json")