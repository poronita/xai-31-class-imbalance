# Accuracy hides the rare class

**Question:** What happens to recall and explanations when positives are rare?

## Result

![result](figure.png)

| setup | accuracy | recall | precision |
|---|---|---|---|
| always say no | 0.9652 | 0.0 | 0.0 |
| default | 0.9752 | 0.3391 | 0.8676 |
| balanced weights | 0.8346 | 0.7011 | 0.136 |
| threshold 0.1 | 0.9486 | 0.5977 | 0.3574 |

Saying no to everyone scores 96.5% accuracy and finds nothing. Balanced weights find 70% of positives at much lower precision.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Synthetic data. The right threshold depends on costs that are not modelled here.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
