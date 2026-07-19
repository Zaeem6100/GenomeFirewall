import os
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from main import run_inference

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    data = request.get_json()

    genome_string = data["sequence_data"]

    with open("received.fasta", "w") as f:
        f.write(genome_string)

    summary = run_inference("received.fasta")

    os.remove("received.fasta")

    return jsonify({"success": True, "summary": summary, "result_folder": "query_genome_results", "image_file": "query_genome.png"})


@app.route("/results/<folder_name>/<filename>")
def serve_result_file(folder_name, filename):
    return send_from_directory(os.path.join("data", folder_name), filename)


@app.route("/demo", methods=["POST"])
def demo():
    # Use the validation file for demo purposes
    demo_file = "validation /562_97311.fna"
    
    if not os.path.exists(demo_file):
        return jsonify({"success": False, "error": "Demo file not found"}), 404

    summary = run_inference(demo_file, name="demo_562_97311_results")

    return jsonify({"success": True, "summary": summary, "result_folder": "demo_562_97311_results", "image_file": "562_97311.png"})


if __name__ == "__main__":
    app.run(debug=True, port=36000, host="0.0.0.0")
