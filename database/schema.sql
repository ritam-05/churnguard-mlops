-- ============================================================================
-- ChurnGuard Supabase PostgreSQL Schema
-- ============================================================================

-- 1. Master Customers Table
CREATE TABLE IF NOT EXISTS customers (
    customer_id         TEXT PRIMARY KEY,
    gender              TEXT NOT NULL CHECK (gender IN ('Male', 'Female')),
    senior_citizen      INTEGER NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner             TEXT NOT NULL CHECK (partner IN ('Yes', 'No')),
    dependents          TEXT NOT NULL CHECK (dependents IN ('Yes', 'No')),
    phone_service       TEXT NOT NULL CHECK (phone_service IN ('Yes', 'No')),
    contract            TEXT NOT NULL CHECK (contract IN ('Month-to-month', 'One year', 'Two year')),
    paperless_billing   TEXT NOT NULL CHECK (paperless_billing IN ('Yes', 'No')),
    payment_method      TEXT NOT NULL CHECK (
        payment_method IN (
            'Electronic check',
            'Mailed check',
            'Bank transfer (automatic)',
            'Credit card (automatic)'
        )
    ),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_customers_contract ON customers (contract);
CREATE INDEX IF NOT EXISTS idx_customers_payment_method ON customers (payment_method);

-- 2. Customer Snapshots (Historical / Monthly Subscription & Billing State)
CREATE TABLE IF NOT EXISTS customer_snapshots (
    snapshot_id         BIGSERIAL PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers (customer_id) ON DELETE CASCADE,
    snapshot_month      DATE NOT NULL,
    data_source         TEXT NOT NULL CHECK (data_source IN ('kaggle_telco', 'simulated_monthly', 'api_input')),
    is_simulated        BOOLEAN NOT NULL DEFAULT FALSE,
    tenure              INTEGER NOT NULL CHECK (tenure >= 0 AND tenure <= 120),
    multiple_lines      TEXT NOT NULL CHECK (multiple_lines IN ('Yes', 'No', 'No phone service')),
    internet_service    TEXT NOT NULL CHECK (internet_service IN ('DSL', 'Fiber optic', 'No')),
    online_security     TEXT NOT NULL CHECK (online_security IN ('Yes', 'No', 'No internet service')),
    online_backup       TEXT NOT NULL CHECK (online_backup IN ('Yes', 'No', 'No internet service')),
    device_protection   TEXT NOT NULL CHECK (device_protection IN ('Yes', 'No', 'No internet service')),
    tech_support        TEXT NOT NULL CHECK (tech_support IN ('Yes', 'No', 'No internet service')),
    streaming_tv        TEXT NOT NULL CHECK (streaming_tv IN ('Yes', 'No', 'No internet service')),
    streaming_movies    TEXT NOT NULL CHECK (streaming_movies IN ('Yes', 'No', 'No internet service')),
    monthly_charges     DOUBLE PRECISION NOT NULL CHECK (monthly_charges >= 0.0),
    total_charges       DOUBLE PRECISION NOT NULL CHECK (total_charges >= 0.0),
    captured_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_customer_snapshot_month UNIQUE (customer_id, snapshot_month, data_source)
);

CREATE INDEX IF NOT EXISTS idx_snapshots_customer_id ON customer_snapshots (customer_id);
CREATE INDEX IF NOT EXISTS idx_snapshots_month ON customer_snapshots (snapshot_month);
CREATE INDEX IF NOT EXISTS idx_snapshots_is_simulated ON customer_snapshots (is_simulated);

-- 3. Predictions History (Append-Only Audit Log)
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id       BIGSERIAL PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers (customer_id) ON DELETE CASCADE,
    snapshot_id         BIGINT REFERENCES customer_snapshots (snapshot_id) ON DELETE SET NULL,
    model_version       TEXT NOT NULL,
    inference_mode      TEXT NOT NULL CHECK (inference_mode IN ('realtime', 'batch')),
    is_simulated        BOOLEAN NOT NULL DEFAULT FALSE,
    churn_probability   DOUBLE PRECISION NOT NULL CHECK (churn_probability >= 0.0 AND churn_probability <= 1.0),
    prediction          INTEGER NOT NULL CHECK (prediction IN (0, 1)),
    risk_category       TEXT NOT NULL CHECK (risk_category IN ('Low', 'Medium', 'High')),
    predicted_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_customer_id ON predictions (customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_predicted_at ON predictions (predicted_at);
CREATE INDEX IF NOT EXISTS idx_predictions_model_version ON predictions (model_version);
CREATE INDEX IF NOT EXISTS idx_predictions_risk_category ON predictions (risk_category);

-- 4. Actual Churn Outcomes (Delayed Ground Truth)
CREATE TABLE IF NOT EXISTS actual_churn_outcomes (
    outcome_id          BIGSERIAL PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers (customer_id) ON DELETE CASCADE,
    snapshot_id         BIGINT REFERENCES customer_snapshots (snapshot_id) ON DELETE SET NULL,
    actual_churn        INTEGER NOT NULL CHECK (actual_churn IN (0, 1)),
    is_simulated        BOOLEAN NOT NULL DEFAULT FALSE,
    observed_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source              TEXT NOT NULL DEFAULT 'billing_system',
    CONSTRAINT uq_outcome_customer_snapshot UNIQUE (customer_id, snapshot_id)
);

CREATE INDEX IF NOT EXISTS idx_outcomes_customer_id ON actual_churn_outcomes (customer_id);
CREATE INDEX IF NOT EXISTS idx_outcomes_observed_at ON actual_churn_outcomes (observed_at);

-- 5. Retention Interventions and Outcomes
CREATE TABLE IF NOT EXISTS retention_interventions (
    intervention_id     BIGSERIAL PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers (customer_id) ON DELETE CASCADE,
    campaign_name       TEXT NOT NULL,
    intervention_type   TEXT NOT NULL CHECK (
        intervention_type IN ('discount_offer', 'contract_upgrade', 'tech_support_perk', 'account_checkup')
    ),
    status              TEXT NOT NULL CHECK (status IN ('offered', 'accepted', 'declined', 'completed')),
    retained_outcome    BOOLEAN,
    monthly_value_saved DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (monthly_value_saved >= 0.0),
    acted_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_interventions_customer_id ON retention_interventions (customer_id);
CREATE INDEX IF NOT EXISTS idx_interventions_acted_at ON retention_interventions (acted_at);

-- 6. Model Metadata & Registry Audit
CREATE TABLE IF NOT EXISTS model_metadata (
    model_record_id     BIGSERIAL PRIMARY KEY,
    model_name          TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    mlflow_run_id       TEXT NOT NULL,
    algorithm           TEXT NOT NULL,
    feature_set         TEXT NOT NULL,
    lifecycle_status    TEXT NOT NULL CHECK (
        lifecycle_status IN ('candidate', 'approved', 'production', 'previous_production', 'rejected', 'rolled_back')
    ),
    cv_roc_auc          DOUBLE PRECISION,
    test_roc_auc        DOUBLE PRECISION,
    test_f1             DOUBLE PRECISION,
    test_recall         DOUBLE PRECISION,
    test_precision      DOUBLE PRECISION,
    registered_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    promoted_at         TIMESTAMPTZ,
    CONSTRAINT uq_model_name_version UNIQUE (model_name, model_version)
);

CREATE INDEX IF NOT EXISTS idx_model_metadata_status ON model_metadata (lifecycle_status);

-- 7. Window-Level Monitoring Metrics (Drift & Rolling Ground-Truth Performance)
CREATE TABLE IF NOT EXISTS monitoring_metrics (
    monitoring_id           BIGSERIAL PRIMARY KEY,
    model_version           TEXT NOT NULL,
    window_start            TIMESTAMPTZ NOT NULL,
    window_end              TIMESTAMPTZ NOT NULL,
    reference_row_count     INTEGER NOT NULL CHECK (reference_row_count >= 0),
    current_row_count       INTEGER NOT NULL CHECK (current_row_count >= 0),
    data_drift_share        DOUBLE PRECISION NOT NULL CHECK (data_drift_share >= 0.0 AND data_drift_share <= 1.0),
    drifted_feature_count   INTEGER NOT NULL CHECK (drifted_feature_count >= 0),
    prediction_drift_score  DOUBLE PRECISION NOT NULL CHECK (prediction_drift_score >= 0.0),
    missing_value_rate      DOUBLE PRECISION NOT NULL CHECK (missing_value_rate >= 0.0 AND missing_value_rate <= 1.0),
    labeled_sample_count    INTEGER NOT NULL DEFAULT 0 CHECK (labeled_sample_count >= 0),
    real_accuracy           DOUBLE PRECISION,
    real_precision          DOUBLE PRECISION,
    real_recall             DOUBLE PRECISION,
    real_f1                 DOUBLE PRECISION,
    real_roc_auc            DOUBLE PRECISION,
    evaluated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_window_order CHECK (window_end >= window_start)
);

CREATE INDEX IF NOT EXISTS idx_monitoring_evaluated_at ON monitoring_metrics (evaluated_at);
CREATE INDEX IF NOT EXISTS idx_monitoring_model_version ON monitoring_metrics (model_version);

-- 8. Feature-Level Drift Results
CREATE TABLE IF NOT EXISTS feature_drift_results (
    feature_drift_id    BIGSERIAL PRIMARY KEY,
    monitoring_id       BIGINT NOT NULL REFERENCES monitoring_metrics (monitoring_id) ON DELETE CASCADE,
    feature_name        TEXT NOT NULL,
    feature_type        TEXT NOT NULL CHECK (feature_type IN ('numeric', 'categorical', 'prediction')),
    stat_test           TEXT NOT NULL,
    drift_score         DOUBLE PRECISION NOT NULL,
    drift_threshold     DOUBLE PRECISION NOT NULL,
    is_drifted          BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_feature_drift_monitoring_id ON feature_drift_results (monitoring_id);
CREATE INDEX IF NOT EXISTS idx_feature_drift_feature_name ON feature_drift_results (feature_name);

-- Optional Retention Helper: Purge detailed feature drift rows older than retention_days
CREATE OR REPLACE FUNCTION purge_old_monitoring_history(retention_days INTEGER DEFAULT 180)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    deleted_count INTEGER;
BEGIN
    DELETE FROM monitoring_metrics
    WHERE evaluated_at < (NOW() - make_interval(days => retention_days));
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END;
$$;