# Customer satisfaction predictor

**Sole project owner · [AtomCode01](https://github.com/AtomCode01)**

Explore how an order might be reviewed on a 1–5 star scale. Enter payment, listing and package details, then optionally add delivery timing. The app updates as you edit, gives a conclusion and shows how changing individual inputs affects the estimate.

![Good review scenario with editable payment and delivery controls](docs/good.png)

## Try the four quick checks

Each button loads the same example order with a different delivery schedule. The buttons set inputs only. Both the displayed score and the conclusion come from the prediction.

| Quick check | Purchase to arrival | Relative to promise | Estimate |
|---|---:|---:|---:|
| [Low](docs/low.png) | 40 days | 25 days late | 1.67 |
| [Average](docs/average.png) | 23 days | 2 days late | 2.84 |
| [Good](docs/good.png) | 16 days | On time | 3.82 |
| [High](docs/high.png) | 3 days | 10 days early | 4.24 |

**Low** is below 2.50, **Average** starts at 2.50, **Good** at 3.50 and **High** at 4.10. These labels are display conventions. Open **More examples** for the original small, everyday and large orders.

### Late delivery

![Low score, follow-up suggestion and score change for on-time arrival](docs/low.png)

The comparison replaces one value at a time with the everyday order's value or a timing reference of 12 days and zero days late. For example, replacing 25 days late with zero while holding arrival time fixed increases this estimate by 1.56 stars. That changes the implied promise date. It cannot prove that changing a promise will improve reviews.

<details>
<summary>Compare the average and high results</summary>

![Average result for a delay of two days](docs/average.png)
![High result for early arrival](docs/high.png)

</details>

## Run locally

Use Python 3.12. From the repository root in Windows PowerShell, run

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r streamlit_cloud/requirements.txt
.\.venv\Scripts\python -m streamlit run streamlit_cloud/app.py
~~~

On Linux or macOS use .venv/bin/python in place of the Windows interpreter path. The app loads [model.pkl](streamlit_cloud/model.pkl) directly. Only load trusted pickle files. The separate ZenML and MLflow pipeline uses the root requirements and is independent of this app.

For Streamlit Community Cloud select **AtomCode01/Customer_satisfaction**, branch **main**, file **streamlit_cloud/app.py**, Python **3.12**. GitHub hosts the code and screenshots. Running the interactive Python app requires a Streamlit server.

## Data and evaluation

The [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) covers 2016–2018. The joined repository CSV has 115,609 rows. Training keeps the first row per order to avoid counting multiple payments or items repeatedly. This simplifies multi-item purchases. Both models use the same 94,485 complete orders with usable delivery dates. Cancelled and undelivered experiences are underrepresented.

| Review | 1 star | 2 stars | 3 stars | 4 stars | 5 stars |
|---|---:|---:|---:|---:|---:|
| Orders | 9,173 | 2,880 | 7,822 | 18,614 | 55,996 |

Customer IDs separate training (75,608 orders) from testing (18,877 orders), using seed 42. IDs and review text never enter the model. Two histogram gradient boosting regressors use partial inverse-frequency weighting, with training weight **(N / (5 × rating count))^0.45**. The delivery model constrains predictions to stay level or decrease as either delivery duration or lateness increases, holding other values fixed.

| Model | Overall MAE ↓ | Equal-weight MAE across five ratings ↓ |
|---|---:|---:|
| Order only, unweighted | 0.984 | 1.470 |
| Order only, balanced | 1.188 | 1.294 |
| With delivery, unweighted | 0.876 | 1.307 |
| With delivery, balanced | 1.024 | 1.144 |

MAE measures average absolute error in stars. Equal-weight MAE averages the five rating-specific errors. The balanced delivery model reduces error on one-star reviews from 2.390 to 2.020 stars, while five-star error rises from 0.710 to 1.127. Overall error increases. This tradeoff gives uncommon ratings more influence. Individual low scores remain difficult to predict.

**Before delivery**, switch timing off or treat the dates as a hypothetical scenario. Actual arrival is only known after delivery. Prices are in Brazilian reais. The model cannot see damage, service conversations or personal preferences. The test split measures performance within this historical sample and does not establish accuracy in new markets.

## Retrain and check

With the app environment active, run the following from the repository root.

~~~bash
python streamlit_cloud/train.py
python streamlit_cloud/check.py
~~~

Training reads data/olist_customers_dataset.csv and replaces the model bundle and [metrics.json](streamlit_cloud/metrics.json). The checks cover the four scenarios, delivery timing and the order-only model. Input definitions and examples live in [schema.py](streamlit_cloud/schema.py).
