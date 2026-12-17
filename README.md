# AEP-FedEdge ECG

AEP-FedEdge is a research prototype for ECG heartbeat classification. The Google Colab notebook compares a centralised 1D CNN with federated training across five simulated clients. It also tests confidence calibration, uncertainty-based routing, and adaptive Grad-CAM on replayed ECG recordings.

[Open the training notebook](AEP_FedEdge_Model_Training.ipynb)

## How it works

1. Extract 252-sample windows from the MIT-BIH MLII lead around reference beat annotations. Use the previous RR interval as an additional input.
2. Split the data by patient into training, validation, and test sets. Classify beats into five AAMI groups (N, S, V, F, Q).
3. Train a centralised CNN. Split the training patients among five clients and train the same architecture with beat-weighted FedAvg and pairwise-masked updates.
4. Use validation data to select the global checkpoint, fit temperature scaling, and set a confidence threshold.
5. Replay a held-out ECG record, route each prediction as `Routine`, `Abnormal`, or `Uncertain`, and generate Grad-CAM when the explanation budget allows.

## Run in Google Colab

1. Download the notebook from this repository and upload it to [Google Colab](https://colab.research.google.com/). A GPU runtime is recommended for training.
2. Download and extract the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) into Google Drive. Update `DATA_DIR` in the notebook to point to that folder. You can also set `DOWNLOAD_TO_COLAB = True` to fetch the dataset into the runtime.
3. Mount Google Drive in the notebook and set `OUTPUT_DIR` to your preferred results folder. Set `PREVIOUS_SPLIT` if you have a saved patient split to reuse.
4. Run the notebook from top to bottom. The first cell installs WFDB. The notebook also uses PyTorch, NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

## Results from the recorded run

The notebook retained 105,006 beats from 45 patients. The held-out MIT-BIH test set contained 21,986 beats from nine patients. The federated checkpoint was selected at round 22 using validation macro-F1.

| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Centralised 1D CNN | 64.09% | 0.3001 |
| Masked FedAvg | 51.70% | 0.2291 |

The routing policy accepted 79.67% of test beats. Among accepted predictions, 40.36% were incorrect. It routed 103 S, V, or F beats to `Routine`. The test set contained six F beats and four Q beats, which limits conclusions for those classes.

## Output files

| File | Contents |
|---|---|
| `record_split.csv` | Patient-level record assignments |
| `client_class_support.csv` | Beat and patient counts for the five clients |
| `centralised_vs_federated.csv` | Held-out accuracy and macro-F1 for both models |
| `fedavg_history.csv` | Round-by-round validation metrics and estimated communication payload |
| `test_routing_summary.csv` | Coverage, accepted error, and abnormal beats routed as routine |
| `edge_replay_events.csv` | Replay predictions, routing decisions, explanation modes, and processing times |
| `federated_model.pt` and `edge_configuration.json` | Selected model weights and inference settings |

## Scope

This is a single-runtime simulation. ECG replay uses reference annotations for beat locations. Pairwise masking demonstrates the aggregation mechanism under the simulation assumptions. The results describe an offline research prototype.
