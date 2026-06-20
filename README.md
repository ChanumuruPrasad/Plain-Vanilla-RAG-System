
# Defence RAG Procurement Policy Reasoning Challenge

## Setup

1. Copy:
   - metaData.csv -> data/metaData.csv
   - test.csv -> data/test.csv

2. Install:
pip install -r requirements.txt

3. Create embeddings:
python ingest.py

4. Set Gemini API key

Windows:
set GOOGLE_API_KEY=YOUR_KEY

Linux:
export GOOGLE_API_KEY=YOUR_KEY

5. Generate submission:
python answer.py

Output:
submission.csv
