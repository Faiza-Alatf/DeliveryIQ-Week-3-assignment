# Model Card: DeliveryIQ Late-Risk Classifier v1

## Problem and intended use
- **Target `y`:** `is_late` (1 = delivery took more than 30 minutes).
- **Prediction moment:** right after checkout.
- **Use:** warn QuickBite operations and customers about high late risk. It supports a human decision; it must not penalise riders or customers.

## Data and leakage check
- 300 fictional orders (`data/delivery_orders.csv`), stratified 60/20/20 split (180/60/60), `random_state=42`, split before any imputer, encoder or scaler is fitted.
- **Features `X`:** distance_km, item_count, estimated_prep_mins, estimated_total_mins (prep + 2 × distance), is_rainy, is_peak_hour.
- **Rejected:** `delivery_mins` (future information that defines the target), `actual_prep_mins` (only known after cooking), `order_id` (identifier with no real signal).

## Validation results (60 orders, 7 late)
| Model | Precision | Recall | F1 |
| --- | --- | --- | --- |
| DummyClassifier (baseline) | 0.00 | 0.00 | 0.00 |
| LogisticRegression | 0.75 | 0.43 | 0.55 |
| **DecisionTree (depth=3), chosen** | 0.50 | 0.71 | **0.59** |
| RandomForest (depth=4) | 0.75 | 0.43 | 0.55 |

Models are compared at the default 0.5 cutoff. The tree had the best F1 and the best recall. The F1 gap is very small for this sample size, so it is not strong evidence that the tree is truly better.

## Cutoff: 0.35
- A false alarm (FP) costs a warning or voucher. A missed late order (FN) means cold food and an unhappy customer. We assumed FN costs 3 × FP.
- Cutoffs from 0.20 to 0.60 all gave identical validation results (cost 11), because the shallow tree outputs only a few distinct probabilities. 0.35 was kept among these ties. The data does not show it is better than 0.50.

| Split | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | 48 | 5 | 2 | 5 | 0.50 | 0.71 | 0.59 |
| Sealed test (scored after choices were locked) | 49 | 4 | 3 | 4 | 0.50 | 0.57 | 0.53 |

## Error analysis (validation)
- **False alarm (FP):** 3.1 km, 2 items, 8 min prep, rainy, peak hour. Predicted 0.75, but it arrived on time. The distance was short; the tree likely gave too much weight to conditions such as peak hour or rain.
- **Missed case (FN):** 3.4 km, 5 items, 13 min prep, dry, off-peak. Predicted 0.00, but it was late. Nothing at checkout in this order looked risky. The cause may be something we do not record, such as rider availability or traffic.

## Fairness and limitations
| Validation subgroup | Orders | Late | Recall | Precision | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| Dry | 48 | 6 | 0.83 | 0.62 | 3 | 1 |
| Rainy | 12 | 1 | 0.00 | 0.00 | 2 | 1 |
| Off-peak | 38 | 2 | 0.00 | n/a (no warnings) | 0 | 2 |
| Peak | 22 | 5 | 1.00 | 0.50 | 5 | 0 |

- The model caught neither late off-peak order, so off-peak customers get less protection. All its false alarms were at peak hour.
- Rainy results rest on a single late order, so no conclusion is possible.
- There is no area or neighbourhood column, so fairness between areas cannot be checked. A real deployment must check this.
- The data is small and fictional. Do not use these numbers for real operations.

## Drift and monitoring
Monsoon weather, road works, new kitchens, rider shortages or a new delivery zone can change the patterns. Log predictions and real outcomes, review precision and recall monthly (and by rain/peak group), and retrain when recall falls clearly below the validation level.

## When NOT to use ML
Do not use ML for a fixed rule such as delivery charge = `distance_km × PKR 50`. Plain code is exact, cheaper and easy to explain.
