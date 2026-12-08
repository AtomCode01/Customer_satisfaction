from pathlib import Path

import pandas as pd
import streamlit as st
from pipelines.deployment_pipeline import continuous_deployment_pipeline
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)

PIPELINE_NAME = "continuous_deployment_pipeline"
PIPELINE_STEP_NAME = "mlflow_model_deployer_step"
OVERVIEW_IMAGE = Path(__file__).parent / "_assets" / "high_level_overview.png"


def get_prediction_service():
    """Returns the running prediction service, or None if nothing is deployed."""
    model_deployer = MLFlowModelDeployer.get_active_model_deployer()
    services = model_deployer.find_model_server(
        pipeline_name=PIPELINE_NAME,
        pipeline_step_name=PIPELINE_STEP_NAME,
        model_name="model",
    )
    return services[0] if services else None


def main():
    st.title("End to End Customer Satisfaction Pipeline with ZenML")

    if OVERVIEW_IMAGE.exists():
        st.image(str(OVERVIEW_IMAGE), caption="High Level Pipeline")

    st.markdown(
        """
    #### Problem Statement
    The objective here is to predict the customer satisfaction score for a given order
    based on features like order status, price, payment, etc. A [ZenML](https://zenml.io/)
    pipeline ingests the data, cleans it, trains and evaluates a model, and deploys it
    with MLflow if it meets the minimum score. This app sends your input to that
    deployed model.

    #### Description of Features
    Enter the product and order details below to get the predicted customer
    satisfaction score.

    | Feature | Description |
    | ------------- | ----------- |
    | Payment Sequential | Customer may pay an order with more than one payment method. If he does so, a sequence will be created to accommodate all payments. |
    | Payment Installments | Number of installments chosen by the customer. |
    | Payment Value | Total amount paid by the customer. |
    | Price | Price of the product. |
    | Freight Value | Freight value of the product. |
    | Product Name length | Length of the product name. |
    | Product Description length | Length of the product description. |
    | Product photos Quantity | Number of product published photos. |
    | Product weight (g) | Weight of the product in grams. |
    | Product length (cm) | Length of the product in centimeters. |
    | Product height (cm) | Height of the product in centimeters. |
    | Product width (cm) | Width of the product in centimeters. |
    """
    )

    payment_sequential = st.sidebar.slider("Payment Sequential", 1, 30, 1)
    payment_installments = st.sidebar.slider("Payment Installments", 1, 24, 1)
    payment_value = st.number_input("Payment Value", min_value=0.0)
    price = st.number_input("Price", min_value=0.0)
    freight_value = st.number_input("Freight Value", min_value=0.0)
    product_name_length = st.number_input("Product name length", min_value=0.0)
    product_description_length = st.number_input(
        "Product Description length", min_value=0.0
    )
    product_photos_qty = st.number_input("Product photos Quantity", min_value=0.0)
    product_weight_g = st.number_input("Product weight (g)", min_value=0.0)
    product_length_cm = st.number_input("Product length (cm)", min_value=0.0)
    product_height_cm = st.number_input("Product height (cm)", min_value=0.0)
    product_width_cm = st.number_input("Product width (cm)", min_value=0.0)

    if st.button("Predict"):
        service = get_prediction_service()
        if service is None:
            st.warning(
                "No deployed model was found. Train and deploy one first with "
                "`python run_deployment.py --config deploy`, or use the button below."
            )
            return
        if not service.is_running:
            service.start(timeout=60)

        # Column names match the training data (including the dataset's own
        # "lenght" spelling).
        df = pd.DataFrame(
            {
                "payment_sequential": [payment_sequential],
                "payment_installments": [payment_installments],
                "payment_value": [payment_value],
                "price": [price],
                "freight_value": [freight_value],
                "product_name_lenght": [product_name_length],
                "product_description_lenght": [product_description_length],
                "product_photos_qty": [product_photos_qty],
                "product_weight_g": [product_weight_g],
                "product_length_cm": [product_length_cm],
                "product_height_cm": [product_height_cm],
                "product_width_cm": [product_width_cm],
            }
        )
        prediction = float(service.predict(df)[0])
        score = min(max(prediction, 1.0), 5.0)  # review scores run from 1 to 5
        st.success(
            f"Predicted customer satisfaction score (scale 1 - 5): {score:.2f}"
        )

    if st.button("Train and deploy a new model"):
        with st.spinner("Running the training and deployment pipeline..."):
            continuous_deployment_pipeline(min_accuracy=0.0, workers=1, timeout=120)
        st.success("Done. You can now use Predict.")


if __name__ == "__main__":
    main()
