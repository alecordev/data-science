# Machine Learning Basics

Machine learning is a branch of computer science in which programs improve at a task by finding patterns in data rather than by following rules written by hand. Instead of telling a computer exactly how to recognise a spam email, we show it many examples of spam and legitimate messages and let an algorithm learn the difference.

## Main types of learning

**Supervised learning** uses labelled examples. Each training example has an input and the correct answer, called a label or target. The model learns a mapping from inputs to outputs. There are two common kinds of problem:

- **Classification** predicts a category, such as whether a transaction is fraudulent.
- **Regression** predicts a number, such as the price of a house.

**Unsupervised learning** works with data that has no labels. The algorithm looks for structure by itself. Clustering groups similar items, such as customers with similar habits. Dimensionality reduction compresses many features into fewer ones while keeping the important variation.

**Reinforcement learning** trains an agent that interacts with an environment, receiving rewards or penalties. It has been used for game-playing systems and robot control.

**Self-supervised learning** creates its own labels from raw data. Large language models, for instance, learn by predicting the next word in a text.

## The standard workflow

1. **Define the problem** and decide how success will be measured.
2. **Collect and clean data.** Real data has missing values, errors and biases.
3. **Choose features**, the measurable properties used as inputs.
4. **Split the data** into training, validation and test sets.
5. **Train a model** by adjusting its parameters to reduce a loss function, which measures how wrong its predictions are.
6. **Tune and compare** models using the validation set.
7. **Evaluate once** on the test set, which has not been used for decisions.
8. **Deploy and monitor**, since data in the real world changes over time.

## Overfitting and underfitting

A model that is too simple fails to capture real patterns, which is underfitting. A model that is too flexible can memorise noise in the training data and perform poorly on new data, which is overfitting. The gap between performance on training and validation data is a warning sign. Remedies include collecting more data, simplifying the model, using regularisation and stopping training early.

## Measuring performance

For classification, accuracy is the share of correct predictions, but it can mislead when classes are imbalanced. If only one percent of transactions are fraud, a model that always says "not fraud" is ninety-nine percent accurate and useless. Precision, recall and the F1 score give a better picture. For regression, common measures are mean absolute error and root mean squared error.

## Common algorithms

Linear and logistic regression, decision trees, random forests, gradient-boosted trees, support vector machines, k-nearest neighbours and neural networks are all widely used. For tables of data, gradient-boosted trees often perform very well. For images, audio and text, deep neural networks usually lead.

## Cautions

Models reflect the data they are trained on. If the data contains bias, the model may reproduce it. Predictions are statistical, not certain, and correlation found by a model does not prove causation. Good practice includes checking results on different groups, documenting limitations and keeping humans involved when decisions affect people.
