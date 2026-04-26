# CSE 476 Final Project — Multi-Domain Reasoning Agent

A multi-agent reasoning system that routes questions across five domains (math, coding, planning, future prediction, common sense) and applies domain-specific inference-time techniques.

## Architecture

`ReasoningAgent` in `agent.py` detects the question domain using keyword heuristics and delegates to the appropriate domain agent. Each domain agent inherits shared LLM infrastructure from `BaseAgent` and implements its own `answer()` method with domain-specific routing and techniques.

## Requirements

- Python 3.10+
- Access to the ASU Voyager/SoL compute cluster (for the OpenAI-compatible API endpoint)

## Installation

```bash
# Clone the repo
git clone https://github.com/pandrewle/cse476-sp26-final-proj.git
cd cse476-sp26-final-proj

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the repo root with your API credentials from the [ASU Voyager Portal](https://voyager.asu.edu):

```
OPENAI_API_KEY=your_key_here
API_BASE=https://openai.rc.asu.edu/v1
MODEL_NAME=qwen3-30b-a3b-instruct-2507
```

## Project Structure

```
cse476_final_project_submission/
    agent.py                  # ReasoningAgent — detects domain, routes to correct agent
    generate_answer_template.py  # Runs agent over test data, writes answers JSON
    agents/
        base_agent.py         # Shared LLM infrastructure and inference-time techniques
        math_agent.py         # Math domain (word problems → CoT, competition → self-refine)
        coding_agent.py       # Coding domain
        common_sense_agent.py # Common sense / reading comprehension
        planning_agent.py     # Planning / PDDL
        future_prediction_agent.py  # Future prediction
final_project_tutorial_and_dev_data/
    cse476_final_project_dev_data.json  # 1000 labeled dev questions
test_agent.py                 # LLM-as-judge evaluator against dev data
```

## Generating Answers for Submission

Run the agent over the test data file and write a answers JSON:

```bash
# Full run (all questions)
python cse476_final_project_submission/generate_answer_template.py
```

The script automatically retries failed requests (up to 3 times with exponential backoff) and saves partial progress to disk before exiting on a fatal error.
