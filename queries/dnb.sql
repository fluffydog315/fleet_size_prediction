/**
Get 
**/
WITH 
    dnb As (
        SELECT *
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_DNB
        WHERE COMPANY_PK IN ({formatted_keys})
    ),
    companysite As (
        {{companysite_query}}
    )
    select pipe.*,
        d.*
        from companysite pipe
        left join dnb d on d.company_pk = pipe.company_pk and d.duns_number = pipe.duns_nmbr

