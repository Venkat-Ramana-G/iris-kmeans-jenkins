# Step 1: use official Python Image
FROM python:3.10-slim

# Step 2: Set working directory
WORKDIR /app

# Step 3: Copy files into the container
COPY iris_predict.py .
COPY requirements.txt .

# Step 4: Install the dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Step 5: Run the script when the container starts
CMD ["python","iris_predict.py"]
