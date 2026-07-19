# Genome Firewall 🧬

Genome Firewall is a real-time, explainable antibiotic resistance prediction system for bacterial whole-genome sequences (WGS), specifically focused on *Escherichia coli*. It combines advanced genomic annotation with machine learning and LLM-driven synthesis to provide clinical-grade insights into antibiotic efficacy.

## 🚀 Key Features

- **Real-time Annotation**: Integrated with **Bakta** for rapid and accurate bacterial genome annotation.
- **Explainable AI**: Combines an ensemble ML model (Random Forest, Decision Tree, Bagging, ExtraTrees) with LLM-based reasoning to explain *why* a specimen is predicted to be resistant.
- **Interactive Dashboard**: A modern web interface for uploading genomes, running screenings, and visualizing results.
- **Demo Mode**: Includes a pre-configured demo using a validation genome (`562_97311.fna`) to showcase the system's capabilities instantly.
- **Dockerized Workflow**: Seamlessly executes heavy-duty bioinformatics tools like Bakta via Docker containers.

## 🛠️ Tech Stack

- **Backend**: Python, Flask, Scikit-learn, Joblib.
- **Bioinformatics**: Bakta (via Docker), AMRFinderPlus.
- **Frontend**: HTML5, CSS3 (Modern dark-themed UI), Vanilla JavaScript.
- **AI/LLM**: Integration for feature selection and final report synthesis.

## 📋 Prerequisites

- Docker installed and running.
- Python 3.9+ environment.
- Bakta database (light version) downloaded in `bakta_db/`.

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Zaeem6100/GenomeFirewall.git
   cd GenomeFirewall
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirments.txt
   ```

3. **Configure Environment**:
   Ensure `HOST_PROJECT_PATH` is set if running in specific environments where Docker needs to map host paths accurately.

## 🏃 Running the Application

1. **Start the Flask server**:
   ```bash
   python app.py
   ```
2. **Access the UI**:
   Open your browser and navigate to `http://localhost:36000`.

3. **Run a Screening**:
   - Click "Upload Assembled Genome" and select a `.fasta` or `.fna` file.
   - Click **RUN SCREENING**.
   - Alternatively, click **RUN DEMO** to see a pre-loaded analysis.

## 📁 Project Structure

- `app.py`: Main Flask application and API endpoints.
- `main.py`: Entry point for the inference engine.
- `src/`: Core logic including agent orchestration, Bakta integration, and LLM processing.
- `templates/`: UI components.
- `data/`: Directory for input genomes and analysis results.
- `pretrained/`: Stored ML models and feature column definitions.
- `validation /`: Validation datasets for demo purposes.

## 📄 License

This project is developed for hackathon purposes. See the license file for more details.
