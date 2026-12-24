# Natural Language Processing — Preprocessing Foundations

**Historical source snapshot:** [2023-05-30 (dbc0cea)](https://github.com/abdullahsoomro/nlp-preprocessing/commit/dbc0ceaed8c2abce36e4b3a7e0745b2e1aa38d03). This README is a retrospective description of that revision, not a claim that documentation or deployment existed on that date.

A practical NLP tutorial and small-scale experimentation notebook showing how raw language becomes numerical features for downstream machine learning.

## Notebook
[Natural_Language_Processing_(NLP)_Basic_Concepts.ipynb](Natural_Language_Processing_(NLP)_Basic_Concepts.ipynb) — worked text-processing and feature-engineering examples.

## Pipeline
1. Tokenize words and sentences with NLTK; compare tokenization with naive whitespace splitting.
2. Remove stopwords/punctuation for a demonstration and inspect bigram collocations. Compare Lancaster and Snowball stemming.
3. Build a small document corpus with pandas and transform it using scikit-learn CountVectorizer and TF-IDF. Inspect vocabulary and IDF weights.
4. Demonstrate the fit/transform boundary on a tiny spam/ham example: fit vocabulary on reference documents, transform incoming text with the same vocabulary.
5. Explore context-dependent word meanings through WordNet and the Lesk algorithm; the notebook also introduces hashing as a concept, without a full hashing-vectorizer experiment.

## Run
Use Python/Jupyter with NLTK, pandas and scikit-learn. Download the NLTK resources needed by the cells (stopwords, Punkt and WordNet; newer versions may require `punkt_tab`). Older vectorizer APIs may require changing `get_feature_names()` to `get_feature_names_out()`.

## Engineering progression
Tokenization, vocabulary consistency and sparse features inform real text-processing pipelines. The [Amazon review experiment](https://github.com/abdullahsoomro/Amazon_Reviews_Unlocked_Mobile_a_Kaggle_dataset) demonstrates earlier applied feature comparisons; the later [Document Classifier API](https://github.com/abdullahsoomro/document-classifier-api) illustrates the same family of techniques in a tested service. This tutorial itself does not train or deploy a production classifier or report benchmark performance.
