# Segmentation Methodology and Business Implications

        ## 1. Objective

        The project combines unsupervised and supervised learning: first discover customer groups, then estimate churn separately inside each group. This produces actionable profiles while allowing risk relationships and decision thresholds to vary by segment.

        ## 2. Data audit

        - 500 customers, 9 original columns, 500 unique IDs
        - No missing values and no duplicate customer IDs
        - 53 churn cases (10.6%)
        - Assignment summary said 4 columns, but the supplied file contains 9 useful columns; all supplied fields are preserved.

        ## 3. Clustering methodology

        `Tenure`, `MonthlyCharges`, and `TotalCharges` were standardized before distance-based clustering. Churn was excluded to prevent target leakage. K-Means was evaluated for K=1 through 8 with the elbow curve and silhouette diagnostics. K=3 was selected as a practical elbow-region solution that creates three actionable groups and preserves enough churn/stay examples for separate model evaluation.

        | Algorithm | Clusters | Noise | Silhouette | ARI vs K-Means |
        | --- | ---: | ---: | ---: | ---: |
        | K-Means | 3 | 0 | 0.2516 | 1.0000 |
| Hierarchical (Ward) | 3 | 0 | 0.2117 | 0.2956 |
| DBSCAN | 2 | 19 | 0.0382 | 0.0031 |

        Hierarchical clustering provides a second partitioning view. DBSCAN tests density-based structure and can label noise; its result is diagnostic rather than the deployment assignment because it does not guarantee every customer receives one of the three business segments.

        ## 4. Segment profiles

        | ID | Segment | Customers | Avg tenure | Avg monthly | Avg total | Churn rate | Dominant contract |
        | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
        | 1 | Premium At-Risk | 174 (34.8%) | 27.5 | 164.8 | 4529.2 | 21.8% | One year |
| 2 | Budget Steady | 167 (33.4%) | 42.2 | 94.6 | 1971.5 | 4.8% | Month-to-month |
| 3 | Loyal Value | 159 (31.8%) | 40.5 | 77.6 | 6299.5 | 4.4% | One year |

        ## 5. Separate prediction models

        Each segment has an independent Random Forest. Within each segment, 75% of rows are used for training and 25% for held-out testing with stratification. A three-fold `GridSearchCV` compares 24 combinations of tree count, maximum depth, minimum split size, and minimum leaf size using ROC-AUC. Class weighting addresses imbalance. The classification threshold is chosen from out-of-fold training predictions only, then frozen before test evaluation.

        | Segment | Accuracy | Precision | Recall | F1 | ROC-AUC |
        | --- | ---: | ---: | ---: | ---: | ---: |
        | Premium At-Risk | 0.9318 | 0.8182 | 0.9000 | 0.8571 | 0.9794 |
| Budget Steady | 0.9762 | 0.6667 | 1.0000 | 0.8000 | 0.9875 |
| Loyal Value | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

        ## 6. Interpretation

        Feature importance is reported separately per segment. It indicates which features the fitted forest relied on, but it does not prove causal effects. Top features:

        - **Budget Steady:** Tenure, MonthlyCharges, TotalCharges, Contract_One year, PaperlessBilling_No
- **Loyal Value:** Tenure, TotalCharges, Contract_Month-to-month, MonthlyCharges, Contract_One year
- **Premium At-Risk:** Tenure, MonthlyCharges, TotalCharges, Contract_Month-to-month, Contract_One year

        ## 7. Business implications

        - Premium At-Risk: prioritize high-recall outreach, service recovery, and value/contract review.
        - Budget Steady: automate inexpensive engagement and reserve incentives for rising-risk cases.
        - Loyal Value: focus on recognition, renewal experience, referrals, and carefully matched upsell.

        ## 8. Illustrative impact scenario

        | Segment | Targeted | Expected saves | Retained revenue | Program cost | Net impact |
        | --- | ---: | ---: | ---: | ---: | ---: |
        | Premium At-Risk | 35 | 4.28 | 3890.28 | 304.68 | 3585.60 |
| Budget Steady | 34 | 1.35 | 586.47 | 189.55 | 396.92 |
| Loyal Value | 32 | 0.86 | 370.98 | 172.37 | 198.61 |

        Assumptions: target the top 20% by modeled risk within each segment, save 15% of expected churners, value six retained months, charge 5 currency units per outreach, and add an incentive cost equal to 20% of one monthly charge per expected save. This is a scenario, not a guaranteed forecast.

        ## 9. Limitations and next steps

        - Segment test sets contain few churn cases, so metrics can change sharply with a small number of customers.
        - The dataset lacks usage, service-quality, support, complaint, and demographic detail.
        - Validate on a future time period, calibrate probabilities, define business-cost thresholds, and monitor drift and fairness.
        - Re-run clustering periodically and check whether segment sizes and meanings remain stable.
