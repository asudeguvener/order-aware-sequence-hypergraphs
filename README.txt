Asude Guvener
CoLA Sequence Hypergraphs

FILES

README.txt           This guide.
Run_in_Colab.ipynb    Run the final comparison in Google Colab.
run.py               Recalculate the final results using saved models.
models.py            The baseline, ordered-pair CNN, and sorted-pair control.
other_ideas.py       Earlier ideas: position weights, neighbors, attention,
                     GRUs, and other positional methods. Not in the final test.
data.py              Load CoLA and build the sentence hypergraph.
train.py             Train models or run optional validation experiments.
requirements.txt     Python packages needed to run the code.
Paper_Notes.txt       Short notes on the background papers.
references.bib        BibTeX citations for the background papers.
results.csv          Final results for all three seeds.
saved/               Files used to reproduce the final results:
  data/              Prepared sentences, word IDs, and word positions.
  checkpoints/       Trained model weights for the nine final runs.
  results/           Saved predictions and sentence disagreements.
  settings.json      Split, model settings, and selected parameters.

RUN

Google Colab:
1. Open Run_in_Colab.ipynb.
2. Click Runtime > Run all.
3. Upload this ZIP when asked.

On a computer with Python installed:
    pip install -r requirements.txt
    python run.py

This checks the three final models using seeds 13, 21, and 42.
It loads trained weights; it does not train the models again.
To retrain instead, run: python run.py --retrain

FINAL MODELS

Baseline        PyG mean aggregation; ignores word order.
Ordered pairs   Keeps the mean and adds a CNN over neighboring word pairs.
Sorted pairs    Uses the same CNN, but sorts words by vocabulary ID.

All three use the same hypergraph and classifier. The aggregation
rule is used during node-to-hyperedge pooling and final sentence readout.

FINAL TEST (mean of three seeds)

                 MCC      Accuracy
Baseline         0.0370   50.94%
Ordered pairs    0.0655   47.92%
Sorted pairs     0.0652   47.76%

The ordered model improved MCC over the baseline, but its result was
almost identical to the sorted control. This does not establish that
original word order caused the improvement.
