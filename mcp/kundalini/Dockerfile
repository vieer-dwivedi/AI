# Build from this folder:  docker build -t kundalini-mcp .
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir "mcp>=1.30"
COPY main.py kundalini_data.py kundalini_server.py ./
COPY data ./data
ENV KUNDALINI_MCP_HOST=0.0.0.0 KUNDALINI_MCP_PORT=8004
EXPOSE 8004
CMD ["python", "main.py", "--http"]
