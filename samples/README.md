# Sample runs

Generate these yourself with real API keys (do not hand-edit the outputs):

```bash
# 1. Clear request: goes straight through, no questions
python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_data_analyst_bangalore

# 2. Ambiguous request: triggers the clarifying pause
python run_cli.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_engineer_texas
```

Each folder gets `brief.json`, `brief.md` and `questions.json` (the questions asked and your answers).
