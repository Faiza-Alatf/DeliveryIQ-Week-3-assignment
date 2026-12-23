# DeliveryIQ: Late-Delivery Warning App (Week 3, Track A)

Predicts at checkout whether a QuickBite order will take more than 30 minutes.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python train.py          # compare models, print metrics, save the pipeline to artifacts/
python predict.py        # reload the pipeline and score data/new_orders.csv
python -m pytest -q tests
streamlit run app.py     # single-order form and batch CSV upload
```

## Files
| File | Purpose |
| --- | --- |
| `pipeline.py` | Safe features and the preprocessing + model `Pipeline` |
| `train.py` | Split, model comparison, cutoff, test evaluation, `joblib.dump` |
| `predict.py` | Input validation (Pydantic), `joblib.load`, batch scoring |
| `app.py` | Streamlit UI |
| `MODEL_CARD.md` | Metrics, error analysis, limitations and responsible use |

Invalid rows (negative distance, flags other than 0/1, missing values) are rejected before the model is called.
