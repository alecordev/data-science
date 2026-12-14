# Data Science Insights

Knowledge, insights and technical answers about data science.

## Contents

- [Is deep learning the best known model for the Iris dataset?](#is-deep-learning-the-best-known-model-for-the-iris-dataset)
- [Pima Indians Diabetes: data characteristics and modelling](#pima-indians-diabetes-data-characteristics-and-modelling)
- [Weekly food demand data: modelling challenges](#weekly-food-demand-data-modelling-challenges)
- [Early stopping and dropout in PyTorch](#early-stopping-and-dropout-in-pytorch)
- [Does NLP benefit from deep learning models?](#does-nlp-benefit-from-deep-learning-models)
- [Neural networks and deep learning: naming distinctions and conventions](#neural-networks-and-deep-learning-naming-distinctions-and-conventions)
- [Multi-class classification with logistic regression](#multi-class-classification-with-logistic-regression)
- [Logistic regression versus gradient-boosted trees](#logistic-regression-versus-gradient-boosted-trees)
- [Can deep learning match or beat GBDT on any task?](#can-deep-learning-match-or-beat-gbdt-on-any-task)
- [Embedding models: training and evaluation](#embedding-models-training-and-evaluation)
- [Training a small language model: stages, data and scale](#training-a-small-language-model-stages-data-and-scale)
- [Common upgrades to a small GPT-style model](#common-upgrades-to-a-small-gpt-style-model)
- [Why JSONL is so widely used for ML data](#why-jsonl-is-so-widely-used-for-ml-data)
- [Byte-pair encoding (BPE): merge rules](#byte-pair-encoding-bpe-merge-rules)

## Is deep learning the best known model for the Iris dataset?

No. Deep learning solves Iris, but nothing makes it the best choice, and there is no single agreed winner. The dataset has only 150 rows and 4 numeric features, and simple models usually do at least as well.

| Model | Why it suits Iris |
|---|---|
| **Linear Discriminant Analysis (LDA)** | Often scores about 98% in cross-validation and has very little to tune. Iris is the dataset Fisher used to introduce linear discriminant analysis in 1936. |
| **Logistic regression** | A simple, fast baseline that also gives class probabilities |
| **SVM** | Works well on small datasets with clear class boundaries |
| **k-nearest neighbours** | Very easy to understand, since it classifies a flower by the most similar known ones |
| **Decision tree or random forest** | A single tree gives readable rules. A forest is more stable but harder to interpret. |

These models typically score in the mid-to-high 90s. These figures come from general knowledge of the dataset, not from a measured comparison.

### Why the models are hard to separate

*Setosa* is easy to tell apart from the other two species. *Versicolor* and *virginica* overlap, so most mistakes happen between them. A more complex model can't make up for information that the four measurements don't contain.

With a small test set, a single split is also unreliable. With 30 test flowers, each one changes the accuracy by about 3.3 points, so a difference of one or two flowers could easily be due to the split.

### Shallow and deep networks

A neural network with only one hidden layer is a shallow network rather than a deep one. In PyTorch, its training loop still has the same basic steps as that of a much larger model.

### When deep learning helps

Deep learning is strongest with large amounts of data such as images, audio and text. For tabular data, simple models and tree-based methods are good starting points. On larger tables, gradient boosting such as XGBoost is a strong option.

### Comparing models fairly

- Test every model on the same repeated, stratified cross-validation splits, so that each split keeps the species in proportion.
- Fit any scaling on the training part only.
- Look at how much the scores vary, as well as the average.
- If settings are tuned to improve a score, keep a separate set of data for the final evaluation so that the score stays meaningful.

## Pima Indians Diabetes: data characteristics and modelling

A binary classification problem: 768 rows, 8 numeric features and the target `Outcome`. The counts below were measured on a copy of the dataset with these dimensions.

- **Class imbalance:** 268 rows (34.9%) are positive. Always predicting negative gives 65.1% accuracy, so accuracy needs that baseline for context. Precision, recall, the confusion matrix and ROC AUC say more.
- **Disguised missing values:** some measurements contain zeros that are physiologically implausible and are generally treated as missing.

| Column | Zeros | Share of rows |
|---|---|---|
| `Insulin` | 374 | 48.7% |
| `SkinThickness` | 227 | 29.6% |
| `BloodPressure` | 35 | 4.6% |
| `BMI` | 11 | 1.4% |
| `Glucose` | 5 | 0.7% |

- **Handling missing values:** only 392 rows have no zero in any of these five columns, so dropping incomplete rows loses about half the data. Imputation keeps them. Imputation and scaling values must come from the training data only. A zero in `Pregnancies` is a valid value.
- **Binary output in PyTorch:** a network can output one raw score (logit) and train with `BCEWithLogitsLoss`, which applies the sigmoid internally. Its `pos_weight` argument can give positive examples more weight. At prediction time, a sigmoid turns the score into a value between 0 and 1.
- **Decision threshold:** 0.5 is not necessarily the best cut-off. Changing it trades precision against recall. It should be chosen on validation data, not test data.
- **Overfitting:** with so little data, comparing training and validation loss matters. Simple models such as logistic regression are useful baselines.

### Measured results: neural network and logistic regression

Setup: a stratified 60/20/20 train, validation and test split (154 test rows), zeros treated as missing, median imputation and standardization fitted on training data, and a 0.5 threshold. The network had one hidden layer of 16 units, dropout 0.2, and Adam with a learning rate of 0.01 and weight decay of 0.01. It used early stopping. Logistic regression used scikit-learn's defaults. Results come from one split and one random seed.

| Model | Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| Always negative | 0.656 | n/a | 0.000 | n/a |
| Neural network | 0.753 | 0.674 | 0.547 | 0.808 |
| Logistic regression | 0.740 | 0.659 | 0.509 | 0.788 |

- The network classified 116 of the 154 test rows correctly and logistic regression 114. A gap this small on one split does not show that either model is better.
- At the 0.5 threshold, the network missed 24 of the 53 positives. Accuracy alone hides this.
- An output close to 0.5 is a borderline result: a very small change in the score can flip the label. A sigmoid output is not necessarily a well-calibrated probability.

## Early stopping and dropout in PyTorch

- **Early stopping:** track the loss on validation data after each epoch, save a copy of the best weights and stop after a set number of epochs without improvement (the patience). Restore the best weights afterwards. `copy.deepcopy(model.state_dict())` takes the copy; without it, the saved values keep changing as training continues.
- **Test data:** it must play no part in choosing when to stop. That is the job of the validation data.
- **When it is the right tool:** early stopping is standard for small or medium datasets that are passed over many times, where the validation loss turns upward once the model starts memorizing. It is also a cheap form of regularization and saves compute.
- **Large language model pretraining usually does not use it.** Training is a fixed budget of steps with a warmup and a decaying learning rate (often cosine to about 10% of the peak). Each batch is new text, so a single pass or fewer than a few passes over the data rarely overfits. The validation loss normally keeps falling until the end, and the learning-rate decay in the last stretch produces much of the final gain. Stopping early on a plateau mid-schedule, while the rate is still high, would cut that gain off.
- **What replaces it:** evaluate periodically, keep the checkpoint with the lowest validation loss, and read the loss curve afterwards. If the training loss keeps falling while the validation loss rises, the data has been repeated too often.
- **Where it does matter for language models:** fine-tuning on a small instruction set for several epochs overfits quickly, and a plateau or rise in validation loss is a real stopping signal. Patience-based stopping also interacts badly with a decaying learning rate, because a plateau at a high rate can still improve later in the schedule.
- **Dropout:** randomly switches off neurons during training to reduce overfitting. `model.train()` turns it on and `model.eval()` turns it off. `torch.no_grad()` is separate: it only stops gradient tracking.

## Weekly food demand data: modelling challenges

A regression problem that predicts `num_orders`. The figures below were measured on a dataset of 456,548 rows covering weeks 1 to 145, 77 centres and 51 meals, with lookup tables for centres and meals.

- **Skewed target:** the mean is 261.9, the median 136 and the maximum 24,299. Training on `log1p(num_orders)` is a common way to reduce the influence of very large values; `expm1` converts predictions back.
- **Time-ordered data:** for forecasting, train on earlier weeks and evaluate on later ones. A random split lets the model learn from the future.
- **Categorical features:** IDs such as centre and meal are labels, not quantities. In PyTorch, `nn.Embedding` can learn a vector for each one.
- **Scale:** there are enough rows to make mini-batch training with a `DataLoader` a natural fit.

## Does NLP benefit from deep learning models?

Yes, greatly. NLP is one of the fields that deep learning has changed most, and transformer models are the leading approach for most language tasks. This comes from general knowledge, not from a measured comparison.

### Why it helps

- **Context:** a transformer represents a word according to the words around it, so "bank" in "river bank" and "bank loan" gets different representations. Bag-of-words and TF-IDF give a word the same identity in both.
- **Word order and long-range links:** these matter for negation, references such as pronouns, and meaning spread across a sentence. Bag-of-words loses order, apart from what short n-grams capture.
- **Learned features:** the model learns useful representations from text, with less manual feature engineering.
- **Transfer learning:** a model pretrained on large amounts of text can be fine-tuned, often with a modest labelled dataset. A large dataset of your own is therefore not always needed.

The gains tend to be largest for translation, question answering, summarisation, text generation and subtle classification.

### When simpler methods are enough

TF-IDF with logistic regression, a linear SVM or naive Bayes is a strong baseline for tasks where particular words are strong clues, such as spam detection and topic classification. These models are fast, cheap, run well on a CPU and are easier to interpret. A transformer may beat them only slightly on such tasks.

Rules or regular expressions can suit text with a fixed, predictable pattern.

### Trade-offs

| Aspect | TF-IDF with a linear model | Transformer |
|---|---|---|
| Computing cost | Low | Higher; training or fine-tuning usually benefits from a GPU |
| Context | Very limited | Strong |
| Interpretability | Word weights can be inspected | Harder to explain |
| Labelled data | Often works well with moderate amounts | Pretrained models can reduce the amount needed |

Pretrained models can carry over biases from their training text, and performance can drop on a language or domain unlike it. Generative models can also produce fluent but false statements.

### Choosing a model

Compare against a simple baseline on the same data splits. Judge quality with a metric suited to the task, alongside speed, memory use and cost.

## Neural networks and deep learning: naming distinctions and conventions

Not every neural network is deep learning. Deep learning is machine learning with neural networks that have several layers of learned transformations.

**Hierarchy:** artificial intelligence ⊃ machine learning ⊃ neural network methods ⊃ deep learning. This is the usual simplified picture.

### Shallow and deep

- **No hidden layer:** inputs connect directly to outputs, as in the original perceptron. Logistic regression can be written this way, as a linear layer followed by a sigmoid.
- **One hidden layer:** conventionally a shallow network.
- **Two or more hidden layers:** commonly called deep. This is a convention, not a strict threshold, and usage varies. Modern deep models often have tens or hundreds of layers.

Depth refers to the number of successive layers, and width to the number of units in a layer. A wide network with one hidden layer is still shallow, whatever its number of parameters. A framework such as PyTorch does not make a model deep.

### Counting layers

Layer counts usually include hidden and output layers but not the input, which learns nothing. A network with 4 inputs, 16 hidden units and 3 outputs is therefore a "two-layer network" with one hidden layer. Stating the number of hidden layers avoids ambiguity. In code, activations and dropout may appear as separate modules, but they are not usually counted as layers when describing depth.

### Common names

| Name | Meaning |
|---|---|
| **ANN** (artificial neural network) or **NN** | The general family, shallow or deep |
| **Perceptron** | Originally a single-layer classifier with a step activation |
| **MLP** (multilayer perceptron) | A fully connected feedforward network with at least one hidden layer. Its activations are usually not the step function of the original perceptron. An MLP can be shallow or deep |
| **Feedforward network** | Information flows from input to output with no recurrent loops. The category is broader than MLPs |
| **Fully connected** or **dense** layer | Each output unit connects to every input unit. `nn.Linear` in PyTorch and `Dense` in Keras |
| **DNN** (deep neural network) | A neural network with multiple hidden layers. Some authors use it to mean a deep MLP |
| **CNN** (convolutional neural network) | Uses convolutions; common for images |
| **RNN** (recurrent neural network) | Processes sequences while carrying a state; LSTM and GRU are variants |
| **Transformer** | Built around attention; widely used for language and increasingly elsewhere |

CNN, RNN and transformer describe architecture, not depth, although those used in practice are usually deep.

### Related distinctions

- **Architecture and model:** the architecture is the structure of a network. A model is usually that structure together with its learned weights.
- **Parameters and hyperparameters:** weights and biases are parameters, learned in training. The number of layers, width and learning rate are hyperparameters, chosen outside the weight updates.
- **Loose usage:** "deep learning" is often used for any work with neural networks. In technical writing, describing the architecture, such as "an MLP with one hidden layer of 16 units", is more precise.

## Multi-class classification with logistic regression

Logistic regression is binary in its basic form, but it extends to multiple classes.

| Approach | How it works | Probabilities |
|---|---|---|
| **Multinomial** (softmax regression) | Fits one model with a linear score per class and applies softmax | Sum to 1 by construction |
| **One-vs-rest** | Fits one binary model per class against all the others and picks the highest score | The separate outputs need not sum to 1 unless normalized |

- **scikit-learn:** with three or more classes, `LogisticRegression` with the default `lbfgs` solver fits a multinomial model. For one-vs-rest, wrap it in `OneVsRestClassifier`. Solver support differs, and the behaviour of some options has changed between versions.
- **PyTorch:** `nn.Linear(n_features, n_classes)` trained with `CrossEntropyLoss` is multinomial logistic regression. Matching a particular library's fit also requires matching regularization and optimizing to convergence.
- **Multi-class and multi-label:** in multi-class problems each example has exactly one class. In multi-label problems it can have several, usually modelled with an independent sigmoid output per label (`BCEWithLogitsLoss` in PyTorch).

## Logistic regression versus gradient-boosted trees

GBDT (gradient-boosted decision trees) adds trees one after another, each one fitted to reduce the errors of the current ensemble. XGBoost, LightGBM, CatBoost and scikit-learn's `HistGradientBoostingClassifier` are implementations. Both approaches handle binary and multi-class problems. This comparison comes from general knowledge, not from a measured benchmark.

| Situation | Often favours |
|---|---|
| Non-linear effects, thresholds or feature interactions that are not known in advance | GBDT |
| Larger tabular datasets with complex patterns | GBDT |
| Missing values | GBDT: many implementations handle them natively; logistic regression usually needs imputation |
| Numeric features on very different scales, or outliers in features | GBDT: tree splits do not need scaling |
| Small datasets, especially with few examples of a class | Logistic regression: less prone to overfitting when suitably regularized |
| Roughly additive, linear effects on the log-odds | Logistic regression |
| Coefficients that must be explained | Logistic regression |
| Very high-dimensional sparse features, such as TF-IDF | Logistic regression is a strong choice |
| Predicting beyond the training range along a linear trend | Logistic regression: tree outputs stay flat beyond the outermost splits |
| Simple, small and fast deployment with little tuning | Logistic regression |

These are tendencies, not rules. There is no row count at which one becomes better.

- **Non-linearity in logistic regression:** transformed features, splines and interaction terms let it model curved relationships. It is linear in its parameters and features, on the log-odds scale.
- **Tuning GBDT:** important settings include the number of trees, learning rate, tree depth or number of leaves, minimum leaf size, row and column sampling, and regularization. Early stopping on validation data can choose the number of trees.
- **Categorical features:** support differs between implementations and versions. CatBoost is designed with them in mind. Logistic regression usually needs them encoded.
- **Probability quality:** neither model guarantees well-calibrated probabilities. Logistic regression is often reasonably calibrated when its form fits the data, but strong regularization and class weighting can distort this. Check with a calibration curve, log loss or the Brier score.
- **Interpretation:** coefficients depend on feature scaling, and correlated features make them harder to interpret. They do not by themselves show causation. SHAP values can help explain GBDT predictions.
- **Comparison:** use the same cross-validation splits, give each model fair tuning and keep a final test set untouched. Choose metrics that reflect the costs of errors. If performance is similar, the simpler model is usually preferable.

## Can deep learning match or beat GBDT on any task?

No, not as a guarantee. On some tasks, tree-based models perform better than the deep learning models they are compared with, particularly on tabular data. The reverse also happens.

### Why flexibility is not enough

- **Universal approximation:** under suitable conditions, a large enough neural network can approximate any continuous function on a bounded domain as closely as required. This says that suitable weights exist, not that training on finite, noisy data will find them or that the result will generalize. Tree ensembles are also very flexible.
- **Inductive bias:** each model family prefers certain kinds of solution. Performance depends on how well that preference fits the data.
- **No free lunch:** averaged over all possible problems, under the theorem's assumptions, no learning algorithm beats every other. It does not say which model will win on real datasets.
- **Limited information:** no model can remove noise that the features cannot explain.
- **Emulation:** a network may be able to represent the function that a tree ensemble computes, but ordinary training need not arrive at it. Copying a fitted ensemble is not the same as learning it from the original data.

### Why trees can have an advantage on tabular data

Grinsztajn, Oyallon and Varoquaux ([NeurIPS 2022](https://arxiv.org/abs/2207.08815)) benchmarked 45 datasets and found that tree-based models remained state of the art on medium-sized tabular data (about 10,000 samples). They examined three challenges for neural networks:

- **Irregular functions:** networks tend towards smooth solutions, while trees easily model abrupt changes.
- **Uninformative features:** the networks studied, especially multilayer perceptrons, were more affected by them.
- **Meaningful columns:** each table column often has its own meaning. A standard multilayer perceptron has no built-in preference for the original axes, while trees split on one column at a time.

These findings apply to the models and data studied, not to every later method.

### Later developments

The picture has narrowed or changed with newer methods. This is an active field, and the points below come from search summaries of the sources, checked on 2026-11-30.

- [TabArena](https://arxiv.org/pdf/2506.16791) (2025), a benchmark that is updated over time, reports that gradient-boosted trees remain strong, while deep learning methods have caught up with larger time budgets and ensembling. Tabular foundation models are particularly strong on small datasets.
- **Tabular foundation models** such as TabPFN are deep networks pretrained to make predictions on new tables. The developers' [TabPFN-3 report](https://arxiv.org/abs/2605.13986) (2026) claims better results than tuned and ensembled baselines on TabArena, and than tuned GBDTs on datasets of up to 1 million training rows and 200 features. These are the developers' own claims.

Rankings depend on dataset size and type, tuning time, ensembling, metric and the models included. Training time, prediction speed, hardware, memory and licensing also affect which model is practical.

### Practical conclusion

Neither family wins everywhere. Deep learning usually leads on images, audio and language. For tabular data, both GBDT and modern deep learning methods are credible candidates, and testing them on the data at hand with fair tuning is the way to decide. A basic multilayer perceptron does not represent all of tabular deep learning.

## Embedding models: training and evaluation

An embedding model maps an input, such as a word, a sentence or a document, to a vector of numbers. Inputs that are similar for the task should end up close together. Embeddings are used for search, recommendation, clustering and as inputs to other models.

### The simplest model

- **Bag of embeddings:** each word has its own learned vector, and a text is represented by the average of its word vectors. In PyTorch this is `nn.EmbeddingBag` with `mode="mean"`. It ignores word order and context, so it is far less capable than a transformer. It is still enough to show how embedding training works.
- **Normalization:** scaling each vector to length 1 means that the dot product of two vectors equals their cosine similarity.
- **Larger models:** a transformer encoder replaces the averaging, and usually starts from pretrained weights. The training idea stays the same.

### Contrastive training

The model needs pairs that should be close, such as a question and its answer or a query and a clicked document. It learns to score a true pair higher than mismatched ones.

- **In-batch negatives:** within a batch of *n* pairs, each query's own document is the correct one and the other *n − 1* documents act as negatives. This needs no labelled negatives.
- **Loss (InfoNCE):** compute the similarity of every query with every document in the batch, divide by a temperature, and apply cross-entropy so that the true pair, on the diagonal, has the highest score. A symmetric version also does this in the document-to-query direction.
- **Temperature:** a small value sharpens the contrast between right and wrong documents. A value that is too small can make training harder or more sensitive to noise. The best value depends on the data and model.
- **Larger batches** provide more negatives per step.
- **Easy and hard negatives:** random negatives are usually easy, and models often benefit from hard negatives that are similar but wrong. Texts that are in fact relevant but labelled as negatives (false negatives) can harm training.
- **Self-supervised pairs:** pairs can be made without labels, for example by splitting a document into two parts or by using two views of the same item.

### Evaluation metrics

Every query is scored against a pool of candidate documents, which are then ranked by score. Relevance is binary here.

| Metric | Definition |
|---|---|
| **recall@k** | The share of a query's relevant documents found in the top *k*, averaged over queries. With one relevant document per query, this is the hit rate: the share of queries whose answer is in the top *k*. |
| **precision@k** | The share of the top *k* results that are relevant |
| **MRR** | The average of 1 / (rank of the first relevant result) |
| **nDCG@k** | DCG@k = sum over ranks *i* ≤ *k* of rel_i / log2(i + 1), divided by the best DCG possible for that query, so that 1.0 is a perfect ranking. Relevant results near the top count more. |

- With a single relevant document per query, nDCG@k equals 1 / log2(rank + 1) when that document is within the top *k* and 0 otherwise. It then carries similar information to recall@k, with more credit for higher positions.
- **Pool size:** scores depend on how many candidates there are. A random ranking of *N* candidates has an expected recall@k of *k* / *N* for a single relevant document. Results are only comparable on pools of similar size and difficulty.
- **Baselines:** always compare with random ranking and a simple lexical method such as TF-IDF or BM25, which can be hard to beat on keyword matching.
- **Evaluation protocol:** hold out whole items for validation and testing, so that the test items never appear in training. Build the vocabulary or scaling from training data only. Choose settings using validation scores, and run the test set once. If the same item can appear several times, remove duplicates before splitting.
- **Ties and ranking:** the way equal scores are ordered can change results slightly. Retrieval over very large collections often uses approximate nearest-neighbour search, which can reduce recall compared with exact search.

### A measured example

An experiment trained a bag-of-embeddings model on 3,241 movies from the IMDB 5000 dataset. Each movie has 5 plot keywords. A query held 2 random keywords and the matching document held the other 3. Keywords never repeated across the two sides, but individual words could. Validation and test sets held 695 movies each, and each query was ranked against all 695 documents. The model had 128 dimensions, temperature 0.3, Adam with a learning rate of 0.01, 40 epochs and batches of 128. Settings were chosen by comparing recall@10 on validation data. The results below are from one split and one random seed.

| Method | recall@1 | recall@10 | recall@50 | nDCG@10 |
|---|---|---|---|---|
| Random | 0.004 | 0.019 | 0.068 | 0.010 |
| TF-IDF on words | 0.058 | 0.171 | 0.239 | 0.109 |
| Trained embedding | 0.069 | 0.233 | 0.374 | 0.144 |

- The trained embedding scored above TF-IDF at every cut-off, so it learned something beyond shared words. For example, "war" and "soldier" retrieved movies about the Gulf War, Gallipoli and D-Day. The gap at *k* = 1 (about 8 queries out of 695) is small enough that it could be due to chance. The larger gaps at *k* = 10 and *k* = 50 are more convincing, though a single seed cannot show how much results vary.
- Overall performance was modest, because keywords from the same movie are only loosely related.
- Under the default settings used first (dimension 64, temperature 0.05), training loss kept falling while validation recall@10 stayed flat at about 0.13, a sign of overfitting. Tuning improved validation recall@10 to about 0.20.

## Training a small language model: stages, data and scale

These points come from general knowledge, not from measurements.

### Stages of a conversational LLM

1. **Tokenizer:** text is split into subword tokens (usually byte-pair encoding, BPE) so that any text maps to a fixed vocabulary. A character-level vocabulary is the simplest option but gives long sequences.
2. **Pretraining (text prediction):** a decoder-only transformer learns next-token prediction on raw text. The loss is cross-entropy between the predicted distribution and the actual next token. The result is a base model that continues text but does not follow instructions.
3. **Supervised fine-tuning (SFT):** the base model is trained further on prompt and response examples written in a chat template (role markers such as user and assistant). The loss is usually computed only on the response tokens. This is what turns a text continuer into an assistant.
4. **Optional preference tuning:** methods such as RLHF or DPO use ranked answers to improve helpfulness and safety. They are not needed for a minimal chat model.

A chat model is therefore a base model plus a further training stage, not a different architecture.

**Instruction-following versus chat.** Instruction tuning trains on single prompt and response pairs ("Summarise this", "Translate that"). A chatbot is the same technique with multi-turn conversations in a role-marked template, so the model also learns to use earlier turns, ask for clarification and keep a consistent style. Mechanically both are SFT with loss on the response tokens, and the difference is in the data format and coverage. Both are fine-tuning of a base model that otherwise only continues text. Model names follow this: "base" (or "pretrained") is the next-token predictor, while "instruct" and "chat" both mean a fine-tuned version, and the two labels overlap heavily. Some releases ship a separate "-instruct" and "-chat" variant, but today one model is usually trained on both kinds of data and sold under either name. Fine-tuned variants differ from each other by training data and template, not by architecture, and a base model is typically the better starting point for further custom fine-tuning because it has not yet been steered toward one style. A base model can be coaxed into answering by a prompt that looks like a transcript or by a few worked examples in the prompt, but this is unreliable, and fine-tuning makes the behaviour dependable. An instruction-tuned model works as a basic chatbot for one-shot questions. Multi-turn ability needs multi-turn examples, and the system prompt, memory of earlier turns and tools are features of the application around the model, not of the weights.

**Tokenizer and embeddings are different things.** The tokenizer is trained once, beforehand, as a separate step on raw text (merge rules, no neural network), and it is then frozen. The token embedding is a lookup table inside the model, one learned vector per token id, initialised randomly and trained together with the rest of the weights by next-token prediction. It is not computed as a separate preprocessing step. Standalone sentence-embedding models (used for search and RAG) are a different kind of model with a different training objective.

### Components of a minimal decoder-only transformer

Token embedding, positional information (learned or rotary), a stack of blocks each with causal self-attention and an MLP (with residual connections and layer normalization), and a final linear layer to vocabulary logits. The causal mask stops a position attending to later tokens. Weight tying of the input embedding and output layer saves parameters.

### Training loop essentials

- Training data is one long token stream, cut into random windows of a fixed context length. The target is the same window shifted by one token.
- AdamW with weight decay, a learning-rate warm-up followed by cosine decay, and gradient clipping at about 1.0 are standard.
- Mixed precision (bfloat16) and gradient accumulation help on limited memory; on a CPU, float32 is simplest.
- Evaluate with validation loss and perplexity (the exponential of the mean cross-entropy). Hold out whole documents so the validation text is unseen. Lower loss means better prediction, and the loss is only comparable between models that use the same tokenizer.

### Scale and data

- Parameter count is roughly 12 × layers × width² for the transformer blocks, plus vocabulary × width for embeddings.
- The Chinchilla result suggests about 20 training tokens per parameter for compute-efficient training. A 10-million-parameter model would want about 200 million tokens.
- With only a few megabytes of text, a model of a few million parameters can produce text with the style and vocabulary of the data but will not reason or answer questions reliably. Small models trained on small, simple corpora (for example TinyStories) can produce coherent short text. Broad conversational ability needs far more data and parameters. Training from scratch on a handful of documents overfits quickly: watch for validation loss rising while training loss falls.
- Fine-tuning an existing pretrained model usually gives a far more capable result than training from scratch with the same effort.

### Embeddings and retrieval are separate from language-model training

**Three kinds of embedder for retrieval.**
- **Hashed TF-IDF (random projection):** each word (and word pair) gets a fixed pseudo-random +1/-1 vector derived from a hash, and a text's vector is the sum of its terms' vectors weighted by TF-IDF, then normalised. This compresses a sparse TF-IDF vector into a fixed number of dimensions. There is no training and no download, and results are exactly reproducible. It matches on shared words, so it works for keyword-style questions but does not know that "car" and "automobile" are related.
- **Pretrained sentence-embedding model (for example all-MiniLM-L6-v2, 384 dimensions):** a small transformer trained by others on large amounts of text pairs, so that texts with similar meaning get nearby vectors. It handles synonyms and paraphrase, and it runs on a CPU. It needs a one-time download of roughly 90 MB.
- **A model you train yourself:** the same idea as the pretrained one, but trained on your own data. With little data and compute it usually retrieves worse than a pretrained model, and its value is control, specialisation or learning.

Cosine-similarity score scales differ between embedders, so the minimum score used to accept a retrieved passage must be tuned per embedder.

**When an embedding model is needed.** A language model does not need one to be trained or to chat. An embedding model is needed whenever text must be compared by meaning: retrieval for RAG, semantic search, deduplication, clustering, classification with few labels, and recommendations. RAG is the most common reason, but not the only one. Training your own is rarely necessary, because small pretrained embedding models (for example MiniLM-class models) work well and run on a CPU. Training one from scratch mainly makes sense for learning, for a specialised domain or language, or for tight control over the data. A cheap hashed bag-of-words embedding is a workable baseline for exact-keyword-heavy text.

A vector store (such as Postgres with pgvector) holds embeddings of document chunks for similarity search. It supports retrieval-augmented generation (RAG): the relevant chunks are retrieved at question time and put in the prompt. It does not change the model weights and is not part of next-token training. RAG is the usual way to make a model answer from private documents, because it keeps knowledge updatable and cites sources, whereas training on documents mainly teaches style and may produce false statements. A brute-force scan over a small number of vectors is fast enough without an index; approximate indexes such as HNSW matter at larger scale.

**Why RAG helps a small model disproportionately (general knowledge, not measured):**
- A model stores facts in its weights, and capacity limits how many it holds reliably. A small model (tens of millions of parameters) knows little and states wrong facts fluently. RAG moves the knowledge out of the weights and into the prompt, so the model only has to read it.
- Reading a passage and copying or rephrasing the answer needs far less capacity than recalling the fact from memory, and a small model can learn it from supervised examples of the form (passage, question, answer taken from the passage). Extractive-style tasks are where small models are most reliable.
- Knowledge becomes updatable and checkable: replace documents without retraining, and show the source passage so users can verify.
- Limits: the gain is for facts, not for reasoning or fluency. The answer can be no better than retrieval (wrong or missing passages give wrong or missing answers). Small models may ignore the context or mix it with memorised errors, so training should include examples where the answer is absent from the passage and the right reply is "the text does not say". A small context window (for example 512 tokens) allows only a few short chunks (roughly 100 to 150 tokens each) plus the question and answer. Embedding quality and chunking often matter more than the generator.
- Evaluate by comparing answers with and without retrieval on questions whose answers are known, and measure retrieval separately (recall@k of the correct passage) from generation (is the answer supported by the passage).

### Document preparation for training

Convert raw files (PDF, HTML, Word) to plain text or markdown, normalise whitespace and encoding, remove duplicates and boilerplate, and split into training and validation sets by document. Data quality affects a small model more than model tweaks do.

### Mixing synthetic text into a pretraining corpus

These points come from general knowledge, not from measurements.

- **What it adds:** model-written explanatory articles supply modern vocabulary, topic coverage and a consistent expository register that old literary corpora lack. Varying the form (explainers, histories, how-it-works pieces, dialogues) and the topic area increases diversity.
- **What it does not add:** the facts are only as reliable as the writer, and a language model can state errors fluently. Synthetic text should be spot-checked, and it carries the writer's style and blind spots.
- **Scale matters:** about 60,000 words is roughly 80,000 tokens, which is under 1% of the corpus a Chinchilla-style budget calls for even at a few million parameters. At that size it shifts style and vocabulary slightly but cannot teach broad knowledge.
- **Risks at scale:** training repeatedly on a model's own output can narrow the distribution and lose rare content (often called model collapse). Keeping real human text as the majority of the mix, and de-duplicating near-identical synthetic documents, reduces this.
- **Validation:** hold out whole documents, and consider reporting loss separately on real and synthetic held-out text, since a mixed validation set hides which source the model fits better.

### Getting a CUDA build of PyTorch with uv

- On Windows, the default PyPI `torch` wheel is CPU-only (`torch.__version__` ends in `+cpu`, `torch.version.cuda` is `None`). On Linux the PyPI wheel is a CUDA build. CUDA wheels for Windows live on the PyTorch index (`download.pytorch.org/whl/cuXXX`).
- uv selects an index per platform with `[tool.uv.sources]` plus a marker (`sys_platform == 'win32'`) and an `explicit = true` `[[tool.uv.index]]`; other platforms keep PyPI. The lockfile must be regenerated, otherwise `uv sync` keeps the old build.
- The wheel bundles its CUDA runtime, so only the NVIDIA driver is needed, not the CUDA Toolkit. Pick an index whose CUDA major version the driver supports (a driver reporting 13.1 can run cu130 wheels). The newest torch release may not exist on every CUDA index, so the resolver can pick an older torch there.

### Why a small from-scratch language model gives poor answers, and what helps

- **Tokens per parameter:** compute-optimal training (Chinchilla) is roughly 20 training tokens per parameter. A ~12M-parameter model wants ~250M tokens; with only ~10M unique tokens it sees the data many times over (many epochs), which memorises rather than generalises. A train loss far below validation loss confirms this; a validation loss that rises while train loss falls is overfitting.
- **Data matters more than tweaks:** at this scale, the biggest levers in order are (1) more unique, clean text (hundreds of millions to billions of tokens), (2) text whose register matches the use case (old public-domain books give archaic prose, which suits neither modern completion nor chat), (3) model size matched to the data, (4) longer training and tuning.
- **Narrow beats broad for small models:** models of 2–30M parameters can write coherent text when the domain is narrow and simple (the TinyStories result). Broad "general knowledge" needs billions of parameters and tokens.
- **Facts are not stored reliably in small models:** they learn style and local grammar first. Factual answers need retrieval (RAG) rather than weights.
- **Chat quality is capped by the base model.** Supervised fine-tuning teaches format, not knowledge. A few hundred templated examples teach almost nothing; useful chat tuning uses tens of thousands of varied, real multi-turn examples (public instruction sets such as Dolly, OpenAssistant, SmolTalk) or strong-model-generated dialogues.
- **Other levers:** a larger vocabulary (16k–32k) once data is large; a longer context (512+); a 2080 Ti-class GPU trains fp16 (no bf16) at very roughly tens of thousands of tokens/s for a model this size, so ~1B tokens is hours, not days (rough estimate, not measured).

### Scaling a small language-model pipeline: data streaming, splits, accumulation and instruction data

- **Streaming a corpus:** large public corpora (FineWeb-Edu, English Wikipedia) can be read as streams, shuffled with a fixed seed and cut at a text budget, so only the needed amount is downloaded and the same sample is reproducible. Roughly 4 characters per token for English: 900 MB of text is about 225M tokens. Streaming shuffles with a bounded buffer, so it is only approximately random; shuffling matters because dumps are often ordered (by date or by title).
- **Preprocessing at scale:** tokenize in batches and append to a flat binary file of integers (uint16 works for vocabularies up to 65,535), then read it with a memory map and sample random windows. Nothing needs to fit in RAM. Train the tokenizer on a capped sample per source so one large source does not dominate the vocabulary, and only on training documents.
- **Document-level validation split by hash:** assigning a document to validation when a hash of its id falls under a threshold keeps the split stable when sources are added or removed (a seeded shuffle would reassign everything). Validation should mix all sources; when it does, evaluate windows spread evenly over the whole file, not the first windows.
- **Gradient accumulation:** summing the gradients of several micro-batches before one optimiser step gives a large effective batch on a small GPU. Divide each loss by the number of micro-batches. With a fp16 gradient scaler, scale each micro-batch loss, then unscale once before clipping.
- **Epochs and model size:** with a fixed token budget, multiple passes (about 2 to 4) over unique data still help, while many more tend to memorise. A larger vocabulary (16k instead of 4k) shortens sequences but adds embedding parameters, which are a large share of a ~40M-parameter model (16384 x 512 is 8.4M).
- **Instruction data:** useful chat fine-tuning sets are tens of thousands of varied examples. Dropping examples longer than the context window is better than truncating them, since truncation teaches the model to stop mid-answer. Datasets differ in length: some general-chat sets have answers so long that under 1% fit in 512 tokens, while rewrite, constraint and summarisation sets mostly fit.

### Designing a small, high-quality hand-written chat set (SFT)

These points come from general knowledge, not from measurements.

- **Role of a curated set:** a few hundred carefully written conversations added to a large public instruction mix mainly teach behaviour: identity, tone, honesty about limits, refusing harmful requests and asking for missing input. They add little knowledge. Upsampling them (for example 3x) increases their influence without new writing, but many repeats risk memorising the exact wording.
- **Coverage over volume:** useful categories are identity and capabilities, small talk, factual Q&A, explanation, summarising and extracting from supplied text, rewriting and tone changes, explicit format constraints (length, lists, one-word answers), arithmetic with shown steps, short code and data-science explanations, multi-turn follow-ups that rely on earlier turns, safety refusals with a helpful alternative, and uncertainty ("I do not know" or "please paste the text").
- **Style that suits a small model:** short, plain, correct answers (a few sentences) that fit the context window. Long or hedged answers give a small model more room to drift. Facts should be ones the writer is certain of, because a model learns invented or wrong facts just as readily as true ones.
- **Teach calibrated behaviour on purpose:** include examples where the right reply is to decline to guess (live data such as weather, prices or the date; unknown names; things the model cannot do such as browsing or running code). Without them, models tend to invent plausible answers.
- **Validation hygiene:** hold out some conversations before duplicating any, otherwise repeated copies leak into the validation set. Keep identity statements consistent across the set, since contradictory self-descriptions are learned as-is.
- **Format checks worth automating:** turns alternate user and assistant, start with a user turn and end with an assistant turn, no empty turns, no duplicate prompts, and token length within the context window (skip, do not truncate, longer examples).

### Writing long synthetic training text: structure and caveats

- **Chapter-then-consolidate:** long synthetic text is more consistent when written as self-contained chapters from a fixed outline (each with its own introduction, examples and exercises) and then concatenated. The consolidated copy should not be added to the same training set as the chapters: identical text counted twice is duplicated data, and exact-hash deduplication will not remove it because the files differ as a whole.
- **Share of the mix matters:** a ~43,000-word book is about 60,000 tokens, which is a tiny fraction (well under 1%) of a 200M-token corpus. It nudges style and vocabulary at best; to change behaviour it would need upweighting (repeating it) or a much larger body of similar text, with the risk of memorising it.
- **Scale of a multi-book set:** five books of about 24,000 to 44,000 words each total roughly 180,000 words (on the order of 250,000 tokens), still around 0.1% of a 225M-token corpus. Narrative and dialogue books run shorter per chapter than technical ones, since stories need no exercises or reference tables.
- **Self-consistency errors in generated puzzles:** long generated text tends to contain puzzles with no unique solution, worked examples whose numbers do not add up, and leftover self-corrections. Each worked example should be re-verified (recompute the arithmetic, check uniqueness of puzzle answers) before the text is used for training.
- **Dialogue and worked examples teach the answer format:** text that contains question/answer pairs, weak-versus-strong rewrites and phrased responses gives a language model examples of the register wanted in answers, which plain expository prose does not.
- **Factual reliability:** summaries of research written from memory, without checking sources, can contain wrong details (years, figures, attributions). A model trained on them can repeat those errors fluently, so such text suits style and structure better than facts.

### Building a small retrieval index (SQLite vectors): design choices and measurements

These points come from a small experiment (about 2,500 passages from 142 articles; 53 questions written in different words from the article titles, one expected article each), so treat the numbers as a sanity check rather than a benchmark.

- **Chunking:** cut at paragraph and sentence boundaries into passages of about 70 to 110 words, keep the title and section, and merge tiny leftovers. Embedding "title. passage" keeps short passages on topic. Prepare chunks in a separate step from embedding, so they can be inspected and the embedder swapped without re-chunking.
- **Storage:** for a few thousand vectors, a plain table with the vector as a float32 BLOB and a brute-force cosine product (one matrix multiplication over L2-normalised vectors) is instant; no vector index is needed. Record the embedder, its settings and a hash of the chunk file in a metadata table so an index can be traced and rebuilt identically.
- **Feature hashing pitfall:** hashing every word and word pair into 2,048 buckets caused so many collisions (tens of thousands of distinct terms, so dozens per bucket) that a rare word such as "sahara" looked as if it appeared in about 230 passages, which ruined the IDF weights. Recall@1 was 0.83. Building an exact vocabulary with exact IDF, then compressing to 1,024 dimensions with a fixed random +1/-1 projection, raised recall@1 to 0.92 with no model. The built-in `hash()` is salted per process, and numpy random streams are not guaranteed across versions, so use a stable hash such as blake2b or crc32 if the index must be reproducible.
- **Lexical versus neural embeddings:** TF-IDF matches shared words, so it is strong on keyword-like questions and weak on paraphrases. A small sentence-embedding model (all-MiniLM-L6-v2, 384 dimensions) reached recall@1 of 0.98 on the same questions and recall@3 of 1.00. Its vectors can differ in the last decimals between machines, so only the lexical index is bit-for-bit reproducible.
- **Relevance threshold:** nearest-neighbour search always returns something, so a minimum cosine score is needed to leave small talk and general questions alone. On the same corpus, related questions scored above about 0.25 with TF-IDF (but about a quarter of real questions scored below it) and above about 0.45 with MiniLM, while small talk scored below about 0.4. The two score ranges overlap for borderline questions, so any threshold trades missed lookups against irrelevant context. Calibrate on questions from your own domain.
- **Evaluate retrieval separately from generation:** recall@k and mean reciprocal rank of the expected source tell you whether the right passage was found; whether the answer follows the passage is a separate measurement.
- **Training a model to use passages:** give it examples in exactly the prompt format used at inference, in three variants: the answer is in the passage, the answer is in one of two passages (a distractor sits beside it), and the answer is absent (reply that the text does not say). Unanswerable examples can be made cheaply by pairing a question with another record's passage.

### all-MiniLM-L6-v2: a small sentence-embedding model

These points come from general knowledge, not from measurements here.

- **What it is:** a sentence-embedding model from the sentence-transformers library. It starts from MiniLM, a small transformer that Microsoft produced by distilling a larger model (the student learns to mimic the teacher's self-attention patterns), and is then trained so that texts with similar meaning get similar vectors.
- **Size and output:** 6 transformer layers, hidden width 384, about 22 million parameters, roughly 90 MB. It maps a text to one 384-dimensional vector (token vectors averaged, then L2-normalised), so cosine similarity is just a dot product. It reads at most about 256 word pieces and ignores the rest, so long documents must be chunked first.
- **Training:** contrastive learning on roughly a billion text pairs (for example questions with answers, titles with bodies, duplicate questions). Matching pairs are pulled together and other texts in the batch are pushed apart.
- **Trade-offs:** fast on a CPU and good for English semantic search, but weaker than larger embedding models on difficult or domain-specific retrieval, and it is a different thing from a generative language model: it produces vectors, not text. Its licence is permissive (Apache 2.0).

### Training a sentence-embedding model from scratch: pair sources and expectations

These points come from general knowledge, not from measurements here (no embedding model has been trained yet).

- **Contrastive objective:** the model maps a pair (anchor, positive) to nearby unit vectors, and every other positive in the batch counts as a negative (InfoNCE, a cross-entropy over the batch's similarity matrix, usually symmetric, with a temperature around 0.05). A bigger batch means more negatives and a harder task; in-batch top-1 accuracy is a cheap validation signal.
- **Pairs without labels:** inverse cloze (one sentence versus the rest of its passage) works on any text, a title or heading versus its passage works on structured documents, and question versus answer pairs are scarce but closest to real use. Sample them afresh each step so a sentence is paired differently every epoch.
- **Fair retrieval testing:** keep the documents that a retrieval test expects as answers out of training, otherwise the model may just memorise them. Hold out validation documents by a hash of the document id.
- **Expectation at small scale:** a few-million-parameter encoder trained from scratch on tens of millions of tokens will usually trail a model trained on about a billion text pairs, and can trail a TF-IDF baseline on keyword-heavy questions. Masked-word pretraining before the contrastive stage, more data, hard negatives from the same document, and larger batches are the usual improvements.
- **Pooling and lengths:** mean pooling of token vectors with padding masked out, then L2 normalisation, so cosine similarity is a dot product. Texts longer than the context are cut, so long documents are chunked first.

### Choosing more training text for a small language model

- **Real text beats more synthetic text for the base model.** Tokens per source matter more than variety of generated topics: hundreds of millions of tokens of clean human text (educational web pages, encyclopaedia articles, public-domain books) move loss far more than a few hundred thousand tokens of generated prose.
- **Encyclopaedia text is high value but factual-register only.** It teaches facts, definitions and neutral prose, but not conversation, so a model trained mostly on it answers questions poorly in dialogue form.
- **Chat quality comes from the instruction stage, not the base text.** The fine-tune data (question/answer turns, multi-turn dialogue, refusals, clarifying questions, short direct answers) sets the answer style. Hundreds to a few thousand clean, consistent examples can shift style noticeably, while noisy or overly long examples hurt a small context window.
- **Useful additional sources:** simplified-language encyclopaedias, textbooks and wikibooks, Q&A sites (check licences, such as attribution and share-alike terms), government and public-domain publications, and children's-story style corpora, which are known to let very small models produce coherent text.
- **Licences and provenance:** share-alike and attribution licences apply to training copies and to redistributed datasets; keep a record of each source and its licence.
- **Measure before adding:** compare validation loss and sampled answers with and without a source; a source that raises loss on the held-out mix may be off-register.

### Repeating versus varying hand-written chat examples

These points come from general knowledge, not from measurements.

- A small model fine-tuned on one wording per behaviour tends to learn the wording, not the behaviour. Several different phrasings of the same intent (and different answers of the same kind) generalise better than the same example repeated, so when the hand-written set is small, replace repetition with variation.
- Add examples where evidence shows a gap: read a few dozen replies from the trained model, group the failures by behaviour (refusals, uncertainty, format following, follow-up questions, answering from a passage), and write more of those. More of what already works adds little.
- Multi-turn data is usually the thinnest part, and context-dependent follow-ups (pronouns, "make it shorter", corrections) are what small models fail at first.
- Keep a separate set of test prompts that is never trained on, so that an improvement in replies is real and not memorised wording.

## Common upgrades to a small GPT-style model

- **Architecture (cheap, well tested):** rotary position embeddings (RoPE) in place of learned absolute positions, which also helps when generating or evaluating at a length different from training; RMSNorm in place of LayerNorm; SwiGLU feed-forward blocks in place of GELU; grouped-query attention to shrink the key/value cache. Gains at tens of millions of parameters are modest but consistent, and they match what current open models use.
- **Data usually matters more than architecture at this scale.** A common target is roughly 20 training tokens per parameter (the compute-optimal ratio), and small models keep improving well past it (several hundred tokens per parameter), because inference cost depends on size, not on how long training ran. Deduplication and quality filtering of web text also give large gains.
- **Preference tuning:** after supervised fine-tuning, direct preference optimization (DPO) trains on pairs of a preferred and a rejected answer, with no separate reward model. It can reduce rambling, refusals that are not needed and made-up answers, but it needs good pairs, and a very small model can lose fluency if it is pushed too hard.
- **Making answers verifiable:** evaluating a chat model against a fixed set of prompts with a rubric or a held-out answer key shows whether a change helped; validation loss alone does not measure instruction following or faithfulness to retrieved text.
- **Retrieval upgrades:** combining keyword search (BM25) with vector search, then re-ranking the top candidates, usually beats vectors alone; chunk size and overlap and a refusal threshold for off-topic questions matter as much as the embedding model.
- **Longer context:** the cost of attention grows with the square of the length, so extending context means more memory per step; RoPE scaling and training a short continuation at the longer length are the usual route.
- **How RoPE works:** each pair of features in a query or key vector is rotated by an angle proportional to the token's position (with a different frequency for each pair). The dot product of a rotated query and key then depends only on the difference between their positions, so attention is relative by construction. It adds no trained parameters and is applied to queries and keys only, not values.
- **SwiGLU sizing:** a gated feed-forward layer has three weight matrices instead of two, so its hidden width is usually set to about 8/3 of the model width (instead of 4x) to keep the parameter count equal.
- **Grouped-query attention and the KV cache:** during generation a model keeps every past token's keys and values in a cache so it does not recompute them; the cache size scales with the number of key/value heads. Sharing key/value heads across groups of query heads shrinks that cache several times over, with a small quality cost. Without a cache (recomputing the whole sequence for every new token), the saving does not appear at inference.
- **Changing several things at once:** a new model that changes the architecture, the data and the evaluation together cannot say which change helped. Attributing a gain needs runs that change one factor at a time, and a few prompts' difference between two runs is within noise when the test set has about a hundred prompts.
- **Rule-based answer checks:** matching required and forbidden phrases in greedy-decoded replies is cheap and repeatable, but it fails correct answers worded differently and passes lucky matches; it is best used to compare models on identical prompts, with the replies read by a person. Prompts that also occur in the training data measure memorisation, so score unseen prompts separately.
- **Faster training:** `torch.compile`, bf16, FlashAttention-style fused attention, and packing several short documents into one sequence (with attention masked between them) raise tokens per second on a GPU.

## Why JSONL is so widely used for ML data

JSONL (JSON Lines, also called NDJSON) stores one complete JSON object per line. It dominates dataset exchange for LLM and NLP work for several practical reasons:

- **Streaming and constant memory.** A reader can process one line at a time, so a multi-gigabyte file never has to fit in RAM. A single big JSON array must be parsed whole (or with a special streaming parser) before any record is usable.
- **Append-friendly.** New records are added by writing a line. Concatenating files is just `cat`, and splitting is `split`, `head` or `tail`. Shuffling, sampling and sharding work with ordinary line tools.
- **Fault tolerant.** A crash mid-write corrupts at most the last line. A truncated JSON array is invalid as a whole.
- **Nested, variable-shape records.** Fields can be lists or objects, such as a chat as a list of `{"role", "content"}` messages, and records may have different keys. CSV forces flat, fixed columns and has awkward quoting and escaping for text containing commas, quotes and newlines.
- **Text-safe.** JSON escapes newlines inside strings, so each record stays on one line even when the text is multi-paragraph. This is the key property for language data.
- **Self-describing and universal.** Keys travel with each record, every language has a JSON parser, and the files are human-readable, diff-able and `grep`-able. That makes them easy to inspect and debug.
- **Compresses well.** Repeated keys compress strongly, so `.jsonl.gz` or `.jsonl.zst` is common, and many tools read it directly.
- **Convention and ecosystem.** Hugging Face Datasets, OpenAI and other fine-tuning APIs, batch inference APIs and many public corpora use it, so it is the default interchange format.

Trade-offs: it is row-oriented and text-based, so it is larger and slower to scan than columnar formats like Parquet, with no schema enforcement and no fast column selection or random access. For large analytics or training pipelines, data is often converted to Parquet or to pre-tokenised binary arrays after the JSONL stage. Reading it requires only a loop, `for line in f: json.loads(line)`, and blank lines or stray trailing commas are errors. The format is not a single valid JSON document.

## Byte-pair encoding (BPE): merge rules

BPE builds a subword vocabulary by repeatedly merging the most frequent adjacent pair of symbols. The output of training is an ordered list of **merge rules** plus the vocabulary they create. It is a counting procedure, not a neural network. The example below was worked by hand.

**Training**
1. Start with a base alphabet: single characters, or in byte-level BPE the 256 possible byte values, so any text can be encoded and nothing is "unknown".
2. Split every word in the training text into base symbols and count how often each word occurs.
3. Count every adjacent pair of symbols across the corpus, weighted by word frequency.
4. Merge the most frequent pair into one new symbol, record the rule (for example `e + s → es`), and replace it everywhere.
5. Repeat steps 3 and 4 until the vocabulary reaches the target size. Vocabulary size is the base alphabet plus the number of merges.

**Worked example.** Words: `low` ×5, `lowest` ×2, `newest` ×6, `widest` ×3, each split into characters.
- The pairs `e s` and `s t` tie at 11. Taking `e s` first gives rule 1: `e + s → es`.
- Now `es t` occurs 11 times, giving rule 2: `es + t → est`.
- Now `w est` occurs 8 times (2 in `lowest`, 6 in `newest`), giving rule 3: `w + est → west`.
- Later merges build `lo`, `low`, and so on. Frequent words become one token and rare words stay as several pieces.

**Encoding new text.** Split the word into base symbols, then apply the learned rules in the order they were learned. The order matters. A word never seen in training, such as `lowest` encoded by a tokenizer that only learned `low` and `est`, still encodes because it falls back to smaller known pieces, down to single characters or bytes.

**Practical points**
- Common words become single tokens and rare words split into subwords, so sequences are shorter than character-level and there is no out-of-vocabulary problem.
- Vocabulary size is a trade-off. A larger vocabulary gives shorter sequences but a bigger embedding table, and rare tokens get little training signal. A small model with a small corpus suits a vocabulary of several thousand to tens of thousands of tokens.
- Tokenizers usually pre-split text with a pattern (words, numbers, punctuation, whitespace) so merges don't cross word boundaries. A space is often attached to the start of the following word.
- Special tokens (end of text, chat role markers) are added outside the merge process and are never split.
- The tokenizer is trained once on a text sample and then frozen. Changing it changes every token id, so a model must be trained with the same tokenizer it will use at inference.
- Related methods are WordPiece (picks merges by likelihood rather than raw frequency) and the Unigram model (starts large and prunes).

