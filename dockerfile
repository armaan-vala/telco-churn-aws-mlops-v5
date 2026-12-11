# Phase 1: Base Image choose karein
# Iska matlab hai ki hum Docker ko bol rahe hain ki official Python 3.10 ka lightweight version (slim) download karke base layer banao.
FROM python:3.10-slim

# Phase 2: Working Directory Set karein
# Container ke andar ek working folder (workspace) create karte hain jahan saara code copy hoga.
WORKDIR /app

# Phase 3: Dependencies Install karein
# Pehle sirf requirements.txt copy karte hain taaki Docker caching ka fayda utha sake (agar code badle toh dependencies bar-bar download na hon).
COPY requirements.txt .

# Pip ko upgrade karke saari required libraries install karein
RUN pip install --no-cache-dir -r requirements.txt

# Phase 4: Project Code aur Model Copy karein
# Ab baaki bacha hua poora project folder (main.py, model_pipeline.joblib, etc.) container ke andar /app mein copy kar do.
COPY . /app

# Phase 5: Port Expose karein
# FastAPI default port 8000 par run hota hai, toh Docker container ko batana padta hai ki is port ko baahar ke liye open rakho.
EXPOSE 8000

# Phase 6: Command to Run the Application
# Jab container start ho, toh apne aap yeh uvicorn server wala command chal padna chahiye.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]