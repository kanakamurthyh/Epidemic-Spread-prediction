Run only:
    python main.py

Keep your dataset here:
    data/cleaned_data.csv

Files:
- main.py            -> only file you run
- model_pipeline.py  -> loading, preprocessing, training, evaluation, forecast
- utils.py           -> helper functions and input selection
- config.py          -> constants

Important:
- Logic is kept the same as the original long code.
- The previous filename problem is fixed because there is no selectors.py file.
- You need these libraries installed:
    pip install pandas numpy scikit-learn xgboost matplotlib
  (matplotlib is not used in this 4-file version, but many users already keep it with the project)
