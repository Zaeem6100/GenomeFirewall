import sys
from pathlib import Path
import os

# Add the current directory to the front of the import path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Now try your import
from src.agent_orchestrator import GenomeAgent

def run_inference(filepath, name="562_97311_results", data_dir="./data"):
    agent = GenomeAgent(data_dir=data_dir)
    report = agent.run(filepath, name)

    return report.overall_summary