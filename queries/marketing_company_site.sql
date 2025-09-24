
WITH clean_customer_data AS (
    -- This entire block will be replaced by the content of current_customers.sql
    {{customer_query}}
)
-- Now, join the clean data with another table
SELECT
    distinct first_cust_key as cust_key,
    account_number,
    duns_nmbr,
    naics_code,
    sic_code,
    num_of_employees,
    c.company_pk,
    c.outstanding_cards_count
FROM
    clean_customer_data c
left join
    GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_MARKETINGCOMPANYSITE pipe
    ON c.company_pk = pipe.company_pk