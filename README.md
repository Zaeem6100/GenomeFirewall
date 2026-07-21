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
- An `OPENAI_API_KEY` (for the LLM-driven report synthesis).
- Bakta database (light version) downloaded in `bakta_db/db-light/` (see setup step below — this is a **one-time** download).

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

3. **Configure the API key (`.env`)**:
   The LLM synthesis step reads `OPENAI_API_KEY` from a `.env` file in the project root (loaded automatically via `python-dotenv`). Create it with:
   ```bash
   echo "OPENAI_API_KEY=sk-..." > .env
   ```
   > `.env` is git-ignored, so your key is never committed.

4. **Download the Bakta database (one-time)**:
   Bakta needs its own reference database to annotate genomes. This is a **one-time** download of several GB — once `bakta_db/db-light/` exists, you can skip this step on subsequent runs.
   ```bash
   docker run --rm \
     -v "$(pwd)/bakta_db:/db" \
     oschwengers/bakta \
     bakta_db download --output /db --type light
   ```
   This creates `bakta_db/db-light/`, which is the path the app expects (see `src/bakta.py`).

   > **Check it downloaded correctly**: confirm the directory exists and is non-empty before running a screening:
   > ```bash
   > ls -lh bakta_db/db-light/
   > ```
   > You should see the database files (e.g. `bakta.db`, `amrfinderplus-db/`, etc.). If the folder is missing or empty, re-run the download command above.

5. **(Optional) Configure Docker host paths**:
   Ensure `HOST_PROJECT_PATH` is set if running in environments where the Docker daemon needs to map host paths accurately (e.g. running the app itself inside a container). When using `docker-compose`, this is set automatically from `${PWD}`.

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
