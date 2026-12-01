# SureRoute

Sorts English bank support messages into 77 problem types. Low-confidence messages go to a human.

## How it works
Message -> TF-IDF (words and word pairs) -> logistic regression -> confidence threshold -> automate, or AI agent (route / ask one question / off-topic / human).

The agent (`openai/gpt-oss-20b` on Groq) runs on request for unsure single messages. It can only choose among the classifier's top 3 labels. Invalid replies, rate limits and outages fall back to a human. CSV mode does not use the agent.
The model trains when the app first starts.

## Classifier results, without the agent (BANKING77 test set, threshold 0.5)
| Measure | Value |
|---|---|
| Accuracy on all messages | 89.4% |
| Handled automatically | 79.1% |
| Accuracy on automated messages | 96.2% |
| Sent to a human | 20.9% |

## Limits
- English banking messages only.
- Off-topic detection only runs on unsure single messages. The agent has not been evaluated for accuracy.
- The threshold results are measured on a benchmark, not live customer traffic.

## Run
    pip install -r requirements.txt
    streamlit run app.py

For the agent, set `GROQ_API_KEY` in Streamlit secrets. Never commit the key.
Tests: `python -m unittest test_agent`

## Data
BANKING77 by PolyAI (Casanueva et al., 2020), CC BY 4.0:
https://github.com/PolyAI-LDN/task-specific-datasets
