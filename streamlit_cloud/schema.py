FIELDS = {
    "payment_value": ("Total amount paid", "float", "e.g. 150.00", "Everything the customer paid for the order."),
    "payment_installments": ("Number of installments", "int", "e.g. 2", "How many instalments the payment was split into (1 = paid at once)."),
    "payment_sequential": ("Payment sequence", "int", "e.g. 1", "Index of this payment, starting at 1."),
    "price": ("Item price", "float", "e.g. 120.00", "Price of the product itself."),
    "freight_value": ("Shipping cost", "float", "e.g. 25.00", "What the delivery cost."),
    "product_name_lenght": ("Product title length", "int", "e.g. 45", "Number of characters in the product title."),
    "product_description_lenght": ("Product description length", "int", "e.g. 600", "Number of characters in the product description."),
    "product_photos_qty": ("Number of photos", "int", "e.g. 2", "Photos shown on the product page."),
    "product_weight_g": ("Weight (grams)", "int", "e.g. 900", "1000 g = 1 kg."),
    "product_length_cm": ("Package length (cm)", "int", "e.g. 30", ""),
    "product_height_cm": ("Package height (cm)", "int", "e.g. 15", ""),
    "product_width_cm": ("Package width (cm)", "int", "e.g. 20", ""),
}

EXAMPLES = {
    "Small, low-cost order": dict(
        payment_value=45.0, payment_installments=1, payment_sequential=1, price=29.9,
        freight_value=12.0, product_name_lenght=38, product_description_lenght=300,
        product_photos_qty=1, product_weight_g=150, product_length_cm=16,
        product_height_cm=5, product_width_cm=11,
    ),
    "Everyday mid-range order": dict(
        payment_value=150.0, payment_installments=2, payment_sequential=1, price=120.0,
        freight_value=25.0, product_name_lenght=45, product_description_lenght=600,
        product_photos_qty=2, product_weight_g=900, product_length_cm=30,
        product_height_cm=15, product_width_cm=20,
    ),
    "Large, heavy, expensive order": dict(
        payment_value=780.0, payment_installments=8, payment_sequential=1, price=699.0,
        freight_value=81.0, product_name_lenght=55, product_description_lenght=1200,
        product_photos_qty=5, product_weight_g=14000, product_length_cm=70,
        product_height_cm=40, product_width_cm=45,
    ),
}



TIMING = ["transit_days", "days_late"]
