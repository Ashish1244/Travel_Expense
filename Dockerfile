# Base Image
 FROM python: 3.10.11

# WorkDir
WORKDIR /app

# Copy
COPY ./app

# Run
RUN pip install -r requirments.txt

# Port
EXPOSE 5000

# Command
CMD ["python", "app.py"]