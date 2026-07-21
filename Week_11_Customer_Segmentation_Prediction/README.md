# Week 11 - Customer Segmentation & Prediction

        A complete, submission-ready advanced machine learning project using K-Means, hierarchical clustering, DBSCAN, and three separately tuned Random Forest churn models.

        ## Project overview

        - **Goal:** Segment customers, predict churn within each segment, and recommend segment-specific actions.
        - **Dataset:** 500 customers, 9 original columns, 53 churn cases.
        - **Clustering:** K-Means deployment segments plus hierarchical and DBSCAN comparison.
        - **Prediction:** One independent Random Forest per segment.
        - **Tuning:** 24 hyperparameter combinations per segment using stratified GridSearchCV.
        - **Evaluation:** Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and CV ROC-AUC.

        ## Folder structure

        ```text
        Week_11_Customer_Segmentation_Prediction/
        |-- customer_segmentation.ipynb
        |-- customer_churn.csv
        |-- segmentation_data.csv
        |-- train_models.py
        |-- predict_customer.py
        |-- test_project.py
        |-- segment_profiles.md
        |-- methodology_report.md
        |-- business_recommendations.md
        |-- business_recommendations.pdf
        |-- model_evaluation_results.csv
        |-- clustering_comparison.csv
        |-- elbow_results.csv
        |-- segment_profiles.csv
        |-- segment_feature_importance.csv
        |-- segment_test_predictions.csv
        |-- business_impact_estimate.csv
        |-- testing_evidence.txt
        |-- requirements.txt
        |-- project_summary.png
        |-- models/
        |   |-- clustering_bundle.joblib
        |   |-- segment_1_random_forest.joblib
        |   |-- segment_2_random_forest.joblib
        |   `-- segment_3_random_forest.joblib
        `-- screenshots/
            |-- 01_data_overview.png
            |-- 02_elbow_silhouette.png
            |-- 03_pca_segments.png
            |-- 04_algorithm_comparison.png
            |-- 05_segment_profiles.png
            |-- 06_segment_confusion_matrices.png
            |-- 07_segment_roc_curves.png
            `-- 08_feature_importance.png
        ```

        ## Setup instructions

        1. Extract the ZIP and open the folder in VS Code.
        2. Create a virtual environment:

           ```bash
           python -m venv venv
           ```

        3. Activate on Windows PowerShell:

           ```powershell
           ./venv/Scripts/Activate.ps1
           ```

           Or Windows Command Prompt:

           ```bat
           venv\Scriptsctivate
           ```

        4. Install dependencies:

           ```bash
           python -m pip install -r requirements.txt
           ```

        5. Open the already-executed notebook:

           ```bash
           jupyter notebook customer_segmentation.ipynb
           ```

        6. Optional reproducibility commands:

           ```bash
           python train_models.py
           python predict_customer.py
           python test_project.py
           ```

        ## Technical architecture

        1. Validate the original data.
        2. Standardize three numerical clustering features without using churn.
        3. compare K-Means, hierarchical clustering, and DBSCAN.
        4. Select a practical three-cluster K-Means solution and assign business names.
        5. Split each segment separately into stratified train/test data.
        6. One-hot encode categories, scale numeric fields, and tune Random Forests with GridSearchCV.
        7. Tune each probability threshold using training-fold predictions only.
        8. Evaluate on unseen segment test rows and export reusable model packages.

        ## Segment profiles

        | ID | Segment | Customers | Avg tenure | Avg monthly | Avg total | Churn rate | Dominant contract |
        | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
        | 1 | Premium At-Risk | 174 (34.8%) | 27.5 | 164.8 | 4529.2 | 21.8% | One year |
| 2 | Budget Steady | 167 (33.4%) | 42.2 | 94.6 | 1971.5 | 4.8% | Month-to-month |
| 3 | Loyal Value | 159 (31.8%) | 40.5 | 77.6 | 6299.5 | 4.4% | One year |

        ## Model evaluation

        | Segment | Accuracy | Precision | Recall | F1 | ROC-AUC |
        | --- | ---: | ---: | ---: | ---: | ---: |
        | Premium At-Risk | 0.9318 | 0.8182 | 0.9000 | 0.8571 | 0.9794 |
| Budget Steady | 0.9762 | 0.6667 | 1.0000 | 0.8000 | 0.9875 |
| Loyal Value | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

        ## Visual documentation

        ![Data overview](screenshots/01_data_overview.png)

        ![Elbow method](screenshots/02_elbow_silhouette.png)

        ![PCA segments](screenshots/03_pca_segments.png)

        ![Algorithm comparison](screenshots/04_algorithm_comparison.png)

        ![Profiles](screenshots/05_segment_profiles.png)

        ![Confusion matrices](screenshots/06_segment_confusion_matrices.png)

        ![ROC curves](screenshots/07_segment_roc_curves.png)

        ![Feature importance](screenshots/08_feature_importance.png)

        ## Testing evidence

        `test_project.py` checks dataset integrity, target leakage prevention, three segment assignments, three clustering algorithms, three tuned models, metric ranges, saved-model prediction, PDF validity, and screenshot count. The exact recorded output is in `testing_evidence.txt`.

        ## Quality checklist

        - [x] Clear project overview and objectives
        - [x] Step-by-step setup instructions
        - [x] Organized code and file hierarchy
        - [x] Executed Day 1-7 notebook
        - [x] K-Means elbow analysis
        - [x] Hierarchical clustering and DBSCAN comparison
        - [x] Three named customer profiles
        - [x] Three separately tuned Random Forest models
        - [x] Accuracy, precision, recall, F1, ROC-AUC, and confusion matrices
        - [x] Model interpretation with segment-specific feature importance
        - [x] Business recommendations and transparent impact scenario
        - [x] Eight visual screenshots
        - [x] Automated testing evidence
        - [x] Methodology, business implications, limitations, and responsible-use notes

        ## Data source

        Assignment link: <https://bit.ly/customer-segmentation-data>. The included file is the validated customer data supplied for the internship project.
