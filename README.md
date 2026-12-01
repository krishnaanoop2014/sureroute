# SureRoute

Sorts English bank support messages into 77 problem types. Low-confidence messages go to a human.

## How it works
Message -> TF-IDF (words and word pairs) -> logistic regression -> confidence threshold -> automate or human review.
The model trains when the app first starts.

## Results (BANKING77 test set, threshold 0.5)
| Measure | Value |
|---|---|
| Accuracy on all messages | 89.4% |
| Handled automatically | 79.1% |
| Accuracy on automated messages | 96.2% |
| Sent to a human | 20.9% |

## Limits
- English banking messages only.
- Unrelated messages are not detected separately; they can still be given a banking label.
- The threshold results are measured on a benchmark, not live customer traffic.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Data
BANKING77 by PolyAI (Casanueva et al., 2020), CC BY 4.0:
https://github.com/PolyAI-LDN/task-specific-datasets
