# Airbnb review sentiment classification with scikit-learn: base models vs ensembles

A university lab notebook that asks whether the sentiment of Airbnb guest reviews is a useful signal next to star ratings, for example for ranking listings. It cleans review text with NLTK, turns it into TF-IDF features, and compares Naive Bayes, a linear SVM and a decision tree with three ensembles (Random Forest, AdaBoost and a voting classifier), then tunes Random Forest with GridSearchCV. The data is 66 Paris listings, so this is a worked example of the method, not evidence about revenue.

**Topics:** natural language processing · sentiment analysis · text classification · TF-IDF · NLTK · scikit-learn · Naive Bayes · SVM · decision tree · Random Forest · AdaBoost · ensemble learning · GridSearchCV · Airbnb data · Jupyter

## What the notebook does

1. Loads `Abnb_paris.csv`: 66 Paris listings with price, rating, reviews, wishlist saves, fees, rooms, a numeric sentiment score and review text.
2. Turns the sentiment score into a label: 1 if 2.5 or higher, otherwise 0 (28 positive, 38 negative).
3. Cleans text: tokenise, lowercase, remove stop words and punctuation (NLTK).
4. Splits 80/20 and builds TF-IDF features.
5. Trains three base models and three ensembles, and reports accuracy, precision, recall, F1, confusion matrices and ROC curves.
6. Tunes Random Forest with GridSearchCV.
7. Answers the lab question on ranking listings by sentiment and ratings together.

## Pipeline

```mermaid
flowchart LR
  csv[("Abnb_paris.csv<br/>66 listings")] --> label["Label: sentiment ≥ 2.5"]
  label --> clean["NLTK cleaning"] --> split["80/20 split<br/>(14 test rows)"]
  split --> tfidf["TF-IDF"]
  tfidf --> base["Naive Bayes · SVM · Decision Tree"]
  tfidf --> ens["Random Forest · AdaBoost · Voting"]
  ens --> grid["GridSearchCV<br/>Random Forest"]
  base --> eval["Accuracy, F1,<br/>confusion matrix, ROC"]
  ens --> eval
  grid --> eval
```

## Results (14 test reviews)

| Model | Accuracy | F1 (positive class) |
|---|---:|---:|
| Decision Tree | 0.86 | 0.80 |
| Random Forest | 0.86 | 0.75 |
| SVM (linear) | 0.79 | 0.73 |
| Naive Bayes | 0.79 | 0.67 |
| Voting ensemble | 0.79 | 0.67 |
| AdaBoost | 0.79 | 0.57 |
| Random Forest after GridSearchCV | 0.79 | 0.57 |

## How to read these numbers

- **One test review is worth 7 percentage points.** With 14 test rows, the difference between 0.79 and 0.86 is a single prediction. None of these models is clearly better than another.
- **Tuning made Random Forest worse** on the test set, which is what noise looks like at this size. Use repeated stratified k-fold cross-validation on all 66 rows instead of one split.
- **Revenue is not modelled.** The notebook discusses whether sentiment could help predict revenue but does not fit a revenue model. To test that, regress a revenue proxy (for example price × reviews) on rating and sentiment and compare the fit.
- **Text and label share a source:** the sentiment score was likely computed from the same review text, so predicting it from that text is easier than a real-world task.

## Tech stack

| Area | Tools |
|---|---|
| Data | pandas, NumPy |
| Text | NLTK (tokeniser, stop words), scikit-learn `TfidfVectorizer` |
| Models | scikit-learn: MultinomialNB, SVC, DecisionTreeClassifier, RandomForestClassifier, AdaBoostClassifier, VotingClassifier, GridSearchCV |
| Plots | Matplotlib |

## Run it

```bash
git clone https://github.com/Muhammad-Hamza-Khan-03/Airbnb-Sentiment-Driven-Revenue-optimization.git
cd Airbnb-Sentiment-Driven-Revenue-optimization
pip install pandas numpy nltk scikit-learn matplotlib jupyter
jupyter notebook 21l_5654_Lab09_Airbnb.ipynb
```

## Files

```
21l_5654_Lab09_Airbnb.ipynb   the full analysis
Abnb_paris.csv                66 Paris listings with review text and sentiment score
```

## What this project shows

- A complete text classification workflow in scikit-learn, from cleaning to evaluation.
- Comparing single models with bagging, boosting and voting ensembles.
- Judging results by test-set size instead of by the top accuracy number.

## Author

Muhammad Hamza Khan, Full-Stack AI Engineer, Lahore, Pakistan · [Portfolio](https://muhammadhamzakhan.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/muhammadhamzakhan/) · [GitHub](https://github.com/Muhammad-Hamza-Khan-03)
