# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: https://huggingface.co/heli2062/lakeshore-ticket-sorter

## What it does

This project sorts Lakeshore Bike Share support messages into four queues: billing, bike_fault, station and account. I fine-tuned DistilBERT and compared it with two cheap baselines on the same rows, with three seeds. The final model is published on the Hugging Face Hub.

## How to run it

```bash
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
python run_experiments.py
python share.py             # writes the model card to model/README.md
python app.py               # opens the app at http://127.0.0.1:7860
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The `model/` folder is not in Git. `python run_experiments.py`
recreates it.

## Data and split

The data comes from `make_tickets()` with its default arguments: 1,200 tickets (bike_fault 347, station 331, billing 277, account 245). 140 messages are vague on purpose, and some mix two topics, so 100% accuracy is not possible.

I split the tickets 60/20/20 with stratification and seed 42: 720 train,
240 validation and 240 test. No `ticket_id` appears in two splits. The small
training samples (50, 100 and 300) are stratified samples from the train split.

## Methods

- **Most common:** always predicts the most common label in the training rows.
- **TF-IDF + logistic regression:** single words and word pairs, C=10.
- **DistilBERT, head only:** the body is frozen and only the classifier head learns.
- **DistilBERT, full fine-tune:** all weights learn.

Both DistilBERT methods use batch size 16 and max length 64. Every method trains on the same sample and is scored on the same validation rows, with seeds 42, 1 and 2.

Settings were chosen on the validation rows with 300 examples and seed 42:

| method | lr | epochs | val accuracy | val macro F1 |
|---|---|---|---|---|
| head only | 1e-3 | 5 | 0.8083 | 0.8090 |
| head only | 1e-3 | 10 | **0.8333** | 0.8381 |
| head only | 5e-3 | 5 | 0.8250 | 0.8265 |
| head only | 5e-3 | 10 | 0.8333 | 0.8345 |
| full fine-tune | 5e-5 | 5 | **0.9167** | 0.9202 |
| full fine-tune | 5e-5 | 10 | 0.9000 | 0.9030 |
| full fine-tune | 1e-4 | 5 | 0.9042 | 0.9067 |
| full fine-tune | 1e-4 | 10 | 0.8958 | 0.8993 |

I used head only with lr 1e-3 for 10 epochs, and full fine-tune with lr 5e-5 for 5 epochs.

## Results

Validation accuracy, mean over three seeds [lowest–highest]. Every run is in
`reports/results.csv`.

| n | most common | TF-IDF | head only | full fine-tune |
|---|---|---|---|---|
| 50 | 0.288 | 0.674 [0.646–0.717] | 0.699 [0.642–0.729] | 0.658 [0.508–0.742] |
| 100 | 0.288 | 0.808 [0.771–0.846] | 0.772 [0.767–0.779] | 0.831 [0.813–0.863] |
| 300 | 0.288 | 0.856 [0.817–0.883] | 0.825 [0.821–0.833] | 0.915 [0.900–0.929] |

![learning curve](reports/learning_curve.png)

Final check (chosen on validation: full fine-tune; 300 examples, seed 42;
test rows scored once):

| method | test accuracy | test macro F1 |
|---|---|---|
| full fine-tune | 0.8917 | 0.8936 |
| TF-IDF | 0.8583 | 0.8581 |
| most common | 0.2917 | 0.1129 |

![confusion matrix](reports/confusion_matrix.png)

Most mistakes go into bike_fault, the most common queue: station → bike_fault (6), billing → bike_fault (5) and account → bike_fault (5).

## Your own 40 messages

| method | accuracy | macro F1 |
|---|---|---|
| full fine-tune | 0.850 | 0.847 |
| TF-IDF | 0.725 | 0.710 |
| most common | 0.250 | 0.100 |

Both models scored lower than on the test set, but TF-IDF dropped much more
(−0.13 against −0.04). TF-IDF failed on typos ("heieght", "rentel") and on words that are not in the training data ("receipt", "payment card"). Both models failed on "Why is it so expensive?" and on messages where the cause and the request are different, like a broken bike plus a refund request.

## Publishing

`share.py` writes the model card to `model/README.md`. `publish.py` uploads the `model/` folder to the Hub. I signed in with `hf auth login`.

The Space is not deployed. Creating a Gradio Space now needs a paid PRO account, so I published only the model. The Space files are ready in `space/`.

## Tests

`python -m pytest` runs 15 tests:

- `test_prepare.py`: the splits do not overlap and keep the label balance
  (seeds 0, 1, 42); the small sample has the right size.
- `test_baselines.py`: TF-IDF beats most common at 100 examples.
- `test_finetune.py`: long texts are cut to max length; head only freezes the
  body and trains only the head; full fine-tune changes the body; the same seed gives the same result; the model can memorize 16 rows.
- `test_share_and_app.py`: a saved model reloads with the same scores; the model card has its headings; the app's scores sum to 1; empty text shows an error.

## Limitations

- All training and test tickets are generated, not real customer messages.
- Settings were chosen with 300 examples and one seed only.
- Three seeds is a small number, and the final model uses one seed.
- English only, and only these four queues.
- My 40 messages were written by one person.
- Messages are cut at 64 tokens. Real customer emails are likely longer, with greetings, signatures and earlier replies, so the important part could be cut off.