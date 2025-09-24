WITH 
    Havill As (
        SELECT COMPANY_PK, max(TOT_VEHICLES) as havill_tot_veh
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_HAVILL
        WHERE COMPANY_PK IN ({formatted_keys})
        GROUP BY 1
    ),
    Polk As (
        SELECT COMPANY_PK, max(FLEET_SIZE) as polk_fleet_size
        FROM GLOBAL_FLEET_ANALYTICS.MARKETING_PIPELINE.DIM_POLK
        WHERE COMPANY_PK IN ({formatted_keys})
        GROUP BY 1
    ),
    companysite As (
        {{companysite_query}}
    )
    select pipe.*,
        polk_fleet_size,
        havill_tot_veh
        from companysite pipe
        left join Polk p on p.company_pk = pipe.company_pk
        left join Havill h on h.company_pk = pipe.company_pk 
