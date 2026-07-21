# Customer Segment Profiles

        ## Method

        K-Means was fitted on standardized `Tenure`, `MonthlyCharges`, and `TotalCharges`. `CustomerID`, categorical fields, and especially `Churn` were not used to form the clusters. The names below were assigned after clustering from observed group characteristics.

        ## Profile summary

        | ID | Segment | Customers | Avg tenure | Avg monthly | Avg total | Churn rate | Dominant contract |
        | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
        | 1 | Premium At-Risk | 174 (34.8%) | 27.5 | 164.8 | 4529.2 | 21.8% | One year |
| 2 | Budget Steady | 167 (33.4%) | 42.2 | 94.6 | 1971.5 | 4.8% | Month-to-month |
| 3 | Loyal Value | 159 (31.8%) | 40.5 | 77.6 | 6299.5 | 4.4% | One year |

        ## 1. Premium At-Risk

        This group has the highest average monthly charge and the highest observed churn rate. Prioritize proactive retention, service recovery, plan-value reviews, and suitable longer-contract incentives. Track recall, complaint resolution, offer acceptance, and 30/90-day churn.

        ## 2. Budget Steady

        This lower-spend group shows relatively stable behavior. Use low-cost digital engagement, transparent billing, relevant bundles, and early alerts when risk rises. Avoid expensive blanket discounts. Track digital engagement, cost per save, and upgrade rate.

        ## 3. Loyal Value

        This group has the highest accumulated charges among the non-premium groups and the lowest observed churn rate. Protect loyalty with recognition, smooth renewal, and carefully selected cross-sell offers. Track renewal, satisfaction, referral, and incremental revenue.

        ## Interpretation cautions

        Segment labels summarize group averages and should not stereotype individuals. The small dataset and low segment-level churn counts make periodic revalidation essential.
