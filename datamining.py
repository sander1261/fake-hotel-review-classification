import math
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from scipy.stats import chi2, norm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

nltk.download('stopwords', quiet=True)
seed = 42

results_dir = Path('results')
results_dir.mkdir(exist_ok=True)


# Data and preprocessing
link = 'https://raw.githubusercontent.com/MichiganNLP/multilingual_reviews_deception/master/data/all_data.csv'
raw = pd.read_csv(link)

english_reviews_df = raw[raw['Review_Language'] == 'English'].copy()
english_reviews_df['review_text'] = (
    english_reviews_df['Upside_Review'].fillna('') + ' ' +
    english_reviews_df['Downside_Review'].fillna('')
).str.strip()

y = english_reviews_df['source']
X_raw = english_reviews_df['review_text']
sentiment = english_reviews_df['Sentiment']

tokenizer = RegexpTokenizer(r'\w+')
stop_words = set(stopwords.words('english'))


def lower_case(list_of_words):
    return [word.lower() for word in list_of_words]


def remove_stopwords(list_of_words):
    return [word for word in list_of_words if word not in stop_words]


X = X_raw.apply(tokenizer.tokenize)
X = X.apply(lower_case)
X = X.apply(remove_stopwords)

X_train, X_test, y_train, y_test, sentiment_train, sentiment_test = train_test_split(
    X, y, sentiment,
    train_size=0.75,
    random_state=seed,
    shuffle=True,
    stratify=y
)

X_train = X_train.apply(lambda x: ' '.join(x))
X_test = X_test.apply(lambda x: ' '.join(x))

vectorizer = CountVectorizer(min_df=3)
X_train_bow = vectorizer.fit_transform(X_train)
X_test_bow = vectorizer.transform(X_test)


# 1. Multinomial naive Bayes
pipeline = Pipeline([
    ('feature_selection', SelectKBest(score_func=mutual_info_classif)),
    ('classifier', MultinomialNB())
])

param_grid = {
    'feature_selection__k': [100, 500, 1000, 1250, 1500, 1750, 2000]
}

nb_model = GridSearchCV(pipeline, param_grid, n_jobs=-1, cv=5)
nb_model.fit(X_train_bow, y_train)

print(f"Naive Bayes: {nb_model.best_params_}, CV accuracy: {nb_model.best_score_:.4f}")


# 2. Logistic regression with Lasso penalty
model = LogisticRegressionCV(
    Cs=[0.001, 0.01, 0.1, 1, 10, 100],
    cv=5,
    penalty='l1',
    max_iter=2000,
    solver='liblinear',
    random_state=seed
)
lr_model = model.fit(X_train_bow, y_train)

print(f"Logistic regression: best C = {lr_model.C_[0]}")


# 3. Single decision tree
decision_tree = DecisionTreeClassifier(random_state=seed)
ccp_alphas = decision_tree.cost_complexity_pruning_path(X_train_bow, y_train).ccp_alphas

param_grid = {
    'max_depth': [None, 100, 250],
    'min_samples_split': [2, 8, 32, 64],
    'min_samples_leaf': [1, 8, 32, 64],
    'max_features': [None, 100, 300, 500, 750, 1000, 1500],
    'ccp_alpha': ccp_alphas[:-1:max(1, len(ccp_alphas) // 10)]
}

dt_model = GridSearchCV(decision_tree, param_grid, cv=5)
dt_model.fit(X_train_bow, y_train)

print(f"Decision tree: {dt_model.best_params_}, CV accuracy: {dt_model.best_score_:.4f}")


# 4. Random forest
max_features = dt_model.best_params_['max_features']
ccp_alpha = dt_model.best_params_['ccp_alpha']
max_depth = dt_model.best_params_['max_depth']
min_samples_leaf = dt_model.best_params_['min_samples_leaf']
min_samples_split = dt_model.best_params_['min_samples_split']

best_params = None
best_oob = 0

for max_samples in np.arange(0.1, 0.8, 0.1):
    rf = RandomForestClassifier(
        max_features=max_features,
        ccp_alpha=ccp_alpha,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_samples=max_samples,
        warm_start=True,
        oob_score=True,
        random_state=seed
    )
    for n_estimators in range(20, 200, 10):
        rf.set_params(n_estimators=n_estimators)
        rf.fit(X_train_bow, y_train)

        oob_score = rf.oob_score_
        if oob_score > best_oob:
            best_oob = oob_score
            best_params = {
                'n_estimators': n_estimators,
                'max_features': max_features,
                'ccp_alpha': ccp_alpha,
                'max_samples': max_samples
            }

rf_model = RandomForestClassifier(
    n_estimators=best_params['n_estimators'],
    max_features=max_features,
    ccp_alpha=ccp_alpha,
    max_samples=best_params['max_samples'],
    max_depth=max_depth,
    min_samples_leaf=min_samples_leaf,
    min_samples_split=min_samples_split,
    random_state=seed
)
rf_model.fit(X_train_bow, y_train)

print(f"Random forest: {best_params}, OOB accuracy: {best_oob:.4f}")


# 5. Gradient boosting
gradient_boosting = GradientBoostingClassifier(random_state=seed)

param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [1, 2, 3]
}

gb_model = GridSearchCV(gradient_boosting, param_grid, scoring='accuracy', n_jobs=-1, cv=5)
gb_model.fit(X_train_bow, y_train)

print(f"Gradient boosting: {gb_model.best_params_}, CV accuracy: {gb_model.best_score_:.4f}")


# Evaluation
def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    return (
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred),
        recall_score(y_test, y_pred),
        f1_score(y_test, y_pred)
    )


model_results = pd.DataFrame([
    ('naive Bayes', *evaluate_model(nb_model, X_test_bow, y_test)),
    ('logistic regression', *evaluate_model(lr_model, X_test_bow, y_test)),
    ('decision tree', *evaluate_model(dt_model, X_test_bow, y_test)),
    ('random forest', *evaluate_model(rf_model, X_test_bow, y_test)),
    ('gradient boosting', *evaluate_model(gb_model, X_test_bow, y_test))
], columns=['model', 'accuracy', 'precision', 'recall', 'f1'])

model_results.to_csv(results_dir / 'model_results.csv', index=False)
print('\nTest results')
print(model_results.to_string(index=False))


tuning_results = pd.DataFrame([
    ('naive Bayes', '5-fold CV', nb_model.best_score_, str(nb_model.best_params_)),
    ('logistic regression', '5-fold CV', lr_model.scores_[1].mean(axis=0).max(), str({'C': lr_model.C_[0]})),
    ('decision tree', '5-fold CV', dt_model.best_score_, str(dt_model.best_params_)),
    ('random forest', 'OOB', best_oob, str({
        **best_params,
        'max_depth': max_depth,
        'min_samples_leaf': min_samples_leaf,
        'min_samples_split': min_samples_split
    })),
    ('gradient boosting', '5-fold CV', gb_model.best_score_, str(gb_model.best_params_))
], columns=['model', 'selection', 'score', 'parameters'])
tuning_results.to_csv(results_dir / 'tuning_results.csv', index=False)


# Feature importance
best_pipeline = nb_model.best_estimator_
full_vocab = vectorizer.get_feature_names_out()
select_vocab = full_vocab[best_pipeline.named_steps['feature_selection'].get_support()]
classifier = best_pipeline.named_steps['classifier']
log_odd = classifier.feature_log_prob_[0] - classifier.feature_log_prob_[1]

nb_features = pd.DataFrame({'word': select_vocab, 'importance': log_odd})
lr_features = pd.DataFrame({
    'word': vectorizer.get_feature_names_out(),
    'importance': lr_model.coef_[0]
})
dt_features = pd.DataFrame({
    'word': vectorizer.get_feature_names_out(),
    'importance': dt_model.best_estimator_.feature_importances_
})
rf_features = pd.DataFrame({
    'word': vectorizer.get_feature_names_out(),
    'importance': rf_model.feature_importances_
})
gb_features = pd.DataFrame({
    'word': vectorizer.get_feature_names_out(),
    'importance': gb_model.best_estimator_.feature_importances_
})

feature_results = pd.concat([
    nb_features[nb_features['importance'] > 0].nlargest(5, 'importance').assign(model='naive Bayes', direction='human'),
    nb_features[nb_features['importance'] < 0].nsmallest(5, 'importance').assign(model='naive Bayes', direction='AI'),
    lr_features[lr_features['importance'] > 0].nlargest(5, 'importance').assign(model='logistic regression', direction='AI'),
    lr_features[lr_features['importance'] < 0].nsmallest(5, 'importance').assign(model='logistic regression', direction='human'),
    dt_features.nlargest(5, 'importance').assign(model='decision tree', direction='overall'),
    rf_features.nlargest(5, 'importance').assign(model='random forest', direction='overall'),
    gb_features.nlargest(5, 'importance').assign(model='gradient boosting', direction='overall')
], ignore_index=True)[['model', 'direction', 'word', 'importance']]

feature_results.to_csv(results_dir / 'feature_importance.csv', index=False)
print('\nMost important features')
print(feature_results.to_string(index=False))


# McNemar's test
critical_value = chi2.ppf(1 - 0.01, df=1)
y_test_list = y_test.to_list()


def mc_nemar(name, clf_A, clf_B):
    y_preds_A = list(clf_A.predict(X_test_bow))
    y_preds_B = list(clf_B.predict(X_test_bow))

    misclassified_A = {i for i in range(len(y_preds_A)) if y_preds_A[i] != y_test_list[i]}
    misclassified_B = {i for i in range(len(y_preds_B)) if y_preds_B[i] != y_test_list[i]}

    n_00 = len(misclassified_A & misclassified_B)
    n_01 = len(misclassified_A - misclassified_B)
    n_10 = len(misclassified_B - misclassified_A)
    n_11 = len(y_test) - (n_00 + n_01 + n_10)

    statistic = ((abs(n_01 - n_10) - 1) ** 2) / (n_01 + n_10) if n_01 + n_10 else 0

    return {
        'comparison': name,
        'both_wrong': n_00,
        'A_wrong_B_correct': n_01,
        'A_correct_B_wrong': n_10,
        'both_correct': n_11,
        'statistic': statistic,
        'p_value': chi2.sf(statistic, df=1),
        'significant': statistic > critical_value
    }


mcnemar_results = pd.DataFrame([
    mc_nemar('naive Bayes vs logistic regression', nb_model, lr_model),
    mc_nemar('decision tree vs random forest', dt_model, rf_model),
    mc_nemar('decision tree vs gradient boosting', dt_model, gb_model),
    mc_nemar('random forest vs gradient boosting', rf_model, gb_model)
])

mcnemar_results.to_csv(results_dir / 'mcnemar_results.csv', index=False)
print("\nMcNemar's tests")
print(mcnemar_results.to_string(index=False))


# Random forest by review sentiment
sentiment_list = sentiment_test.to_list()
rf_preds = rf_model.predict(X_test_bow)
rf_preds_pos = [rf_preds[i] for i in range(len(rf_preds)) if sentiment_list[i] == 'POS']
rf_preds_neg = [rf_preds[i] for i in range(len(rf_preds)) if sentiment_list[i] == 'NEG']

y_pos = [y_test_list[i] for i in range(len(rf_preds)) if sentiment_list[i] == 'POS']
y_neg = [y_test_list[i] for i in range(len(rf_preds)) if sentiment_list[i] == 'NEG']

pos_correct = sum(rf_preds_pos[i] == y_pos[i] for i in range(len(y_pos)))
neg_correct = sum(rf_preds_neg[i] == y_neg[i] for i in range(len(y_neg)))

error_rate_pos = 1 - pos_correct / len(y_pos)
error_rate_neg = 1 - neg_correct / len(y_neg)

n_pos = len(y_pos)
n_neg = len(y_neg)
p_pos = error_rate_pos
p_neg = error_rate_neg
p_pooled = ((n_pos - pos_correct) + (n_neg - neg_correct)) / (n_pos + n_neg)
se = math.sqrt(p_pooled * (1 - p_pooled) * (1 / n_pos + 1 / n_neg))

z_score = (p_pos - p_neg) / se if se else 0
p_value = 2 * norm.sf(abs(z_score)) if se else 1

sentiment_results = pd.DataFrame([
    ('POS', n_pos, pos_correct, pos_correct / n_pos, error_rate_pos),
    ('NEG', n_neg, neg_correct, neg_correct / n_neg, error_rate_neg)
], columns=['sentiment', 'reviews', 'correct', 'accuracy', 'error_rate'])

sentiment_results.to_csv(results_dir / 'sentiment_results.csv', index=False)
pd.DataFrame([{
    'z_score': z_score,
    'p_value': p_value,
    'significant': p_value < 0.05
}]).to_csv(results_dir / 'sentiment_test.csv', index=False)

print('\nRandom forest by sentiment')
print(sentiment_results.to_string(index=False))
print(f'z-score: {z_score:.4f}, p-value: {p_value:.4f}, significant: {p_value < 0.05}')
