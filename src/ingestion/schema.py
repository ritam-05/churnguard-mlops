from pandera import Check, Column, DataFrameSchema


YES_NO = ["Yes", "No"]
YES_NO_NO_INTERNET = ["Yes", "No", "No internet service"]
YES_NO_NO_PHONE = ["Yes", "No", "No phone service"]


def get_telco_schema(include_target: bool = True) -> DataFrameSchema:
    """Return the Pandera validation schema for cleaned Telco customer data.

    Args:
        include_target: If True, requires the binary 'Churn' target column (0 or 1).
            Set to False when validating unlabeled inference batches.
    """
    columns = {
        "customerID": Column(
            str,
            nullable=False,
            unique=True,
            checks=Check.str_length(min_value=1),
        ),
        "gender": Column(str, nullable=False, checks=Check.isin(["Male", "Female"])),
        "SeniorCitizen": Column(int, nullable=False, checks=Check.isin([0, 1])),
        "Partner": Column(str, nullable=False, checks=Check.isin(YES_NO)),
        "Dependents": Column(str, nullable=False, checks=Check.isin(YES_NO)),
        "tenure": Column(int, nullable=False, checks=Check.in_range(0, 120)),
        "PhoneService": Column(str, nullable=False, checks=Check.isin(YES_NO)),
        "MultipleLines": Column(str, nullable=False, checks=Check.isin(YES_NO_NO_PHONE)),
        "InternetService": Column(
            str, nullable=False, checks=Check.isin(["DSL", "Fiber optic", "No"])
        ),
        "OnlineSecurity": Column(str, nullable=False, checks=Check.isin(YES_NO_NO_INTERNET)),
        "OnlineBackup": Column(str, nullable=False, checks=Check.isin(YES_NO_NO_INTERNET)),
        "DeviceProtection": Column(str, nullable=False, checks=Check.isin(YES_NO_NO_INTERNET)),
        "TechSupport": Column(str, nullable=False, checks=Check.isin(YES_NO_NO_INTERNET)),
        "StreamingTV": Column(str, nullable=False, checks=Check.isin(YES_NO_NO_INTERNET)),
        "StreamingMovies": Column(str, nullable=False, checks=Check.isin(YES_NO_NO_INTERNET)),
        "Contract": Column(
            str,
            nullable=False,
            checks=Check.isin(["Month-to-month", "One year", "Two year"]),
        ),
        "PaperlessBilling": Column(str, nullable=False, checks=Check.isin(YES_NO)),
        "PaymentMethod": Column(
            str,
            nullable=False,
            checks=Check.isin(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ]
            ),
        ),
        "MonthlyCharges": Column(
            float, nullable=False, checks=Check.greater_than_or_equal_to(0.0)
        ),
        "TotalCharges": Column(
            float, nullable=False, checks=Check.greater_than_or_equal_to(0.0)
        ),
    }

    if include_target:
        columns["Churn"] = Column(int, nullable=False, checks=Check.isin([0, 1]))

    return DataFrameSchema(
        columns=columns,
        strict=True,  # Reject unexpected extra columns
        coerce=True,  # Safely coerce compatible numeric types (e.g., int64 -> float64)
    )