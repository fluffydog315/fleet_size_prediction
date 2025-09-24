/**
The query's main goal is to produce a standardized list that cleanly maps a single company identifier (company_pk) 
to a single customer identifier (cust_key) for analysis.
The final result is a de-duplicated table providing a clean, one-to-one mapping between a company (company_pk) and a single, 
consistent customer identifier (first_cust_key), ready for reliable analysis.
**/
WITH
    -- CTE: Customer
    -- Purpose: Creates a base list of significant customers by filtering for those
    -- who have a total of 20 or more outstanding cards across all their accounts.
    Customer AS (
        SELECT
            mac.cust_key,
            mac.customer_accounts,
            mac.outstanding_cards_count
        FROM
            GLOBAL_FLEET_ANALYTICS.MARKETING.ma_customers AS mac
        WHERE
            mac.outstanding_cards_count >= 20
    ),
    -- CTE: Accts
    -- Purpose: Gathers all non-terminated accounts associated with the significant customers
    -- identified in the 'Customer' CTE. It enriches account-level data with the customer's
    -- total outstanding card count.
    Accts AS (
        SELECT
            maa.*,
            cust_key,
            customer.outstanding_cards_count AS customer_outstanding_cards_count
        FROM
            GLOBAL_FLEET_ANALYTICS.MARKETING.ma_accounts AS maa
            INNER JOIN customer ON customer.cust_key = (maa.gtm_customer_name || maa.program_id)
        WHERE
            account_status_desc <> 'Terminated'
    ),
    -- CTE: dim_acc
    -- Purpose: Links the marketing accounts from the 'Accts' CTE to the analytics dimension table
    -- ('dim_account') to retrieve the master company identifier (company_pk).
    dim_acc AS (
        SELECT DISTINCT
            company_pk,
            dim_acct.account_number,
            cust_key,
            dim_acct.company,
            accts.outstanding_cards_count
        FROM
            GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.dim_account AS dim_acct
            INNER JOIN accts ON dim_acct.account_number = accts.source_account_id
        WHERE
            1 = 1
    ),
    -- CTE: abnormal_company_pk
    -- Purpose: Identifies data quality issues by finding company_pk values that are
    -- incorrectly associated with more than one unique cust_key.
    abnormal_company_pk AS (
        SELECT
            company_pk,
            COUNT(DISTINCT cust_key) AS cnt_cust_key
        FROM
            dim_acc
        GROUP BY
            company_pk
        HAVING
            COUNT(DISTINCT cust_key) > 1
    ),
    -- CTE: abnormal_cust_key
    -- Purpose: Identifies the inverse data quality issue by finding cust_key values
    -- that are incorrectly associated with more than one unique company_pk.
    abnormal_cust_key AS (
        SELECT
            cust_key,
            COUNT(DISTINCT company_pk) AS cnt_company_pk
        FROM
            dim_acc
        GROUP BY
            cust_key
        HAVING
            COUNT(DISTINCT company_pk) > 1
    ),
    -- CTE: fixed_multiple_cust_key_at_dim_acc
    -- Purpose: Cleans the dataset by removing the problematic records identified in the
    -- 'abnormal_cust_key' CTE, ensuring a cleaner set for the next step.
    fixed_multiple_cust_key_at_dim_acc AS (
        SELECT
            *
        FROM
            dim_acc
        WHERE
            cust_key NOT IN (
                SELECT
                    cust_key
                FROM
                    abnormal_cust_key
            )
    ),
    -- CTE: collapse_company_pks_at_dim_acc
    -- Purpose: Resolves the "one-company-to-many-cust-keys" issue by assigning a single,
    -- consistent cust_key to each company_pk. It uses the first cust_key found for each company.
    collapse_company_pks_at_dim_acc AS (
        SELECT DISTINCT
            company_pk,
            account_number,
            outstanding_cards_count,
            first_value(cust_key) OVER (
                PARTITION BY
                    company_pk
                ORDER BY
                    cust_key
            ) AS first_cust_key
        FROM
            fixed_multiple_cust_key_at_dim_acc
    ),
    -- CTE: abnormal_cust_key_company_overview
    -- Purpose: A diagnostic CTE used for analysis. It counts how many distinct company_pk's
    -- are associated with each problematic cust_key to understand the scale of the data issue.
    abnormal_cust_key_company_overview AS (
        SELECT
            COUNT(DISTINCT company_pk) AS missing_company_pk,
            abnormal_cust_key.cust_key
        FROM
            abnormal_cust_key,
            dim_acc
        WHERE
            dim_acc.cust_key = abnormal_cust_key.cust_key
        GROUP BY
            2
        HAVING
            COUNT(*) > 1
        ORDER BY
            1 DESC
    )
--CREATE OR REPLACE VIEW vw_clean_customer_company_map AS
SELECT
    *
FROM
    collapse_company_pks_at_dim_acc