# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Install Docker CLI to allow the app to run internal containers (requires socket mounting)
RUN apt-get update && apt-get install -y \
    docker.io \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirments.txt .

# Install any needed packages specified in requirments.txt
RUN pip install --no-cache-dir -r requirments.txt

# Copy the rest of the application code into the container
COPY . .

# Expose the port the app runs on
EXPOSE 5000

# Set environment variables
ENV FLASK_APP=app.py
ENV PYTHONPATH=/app

# Run the application
CMD ["python", "app.py"]
