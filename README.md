# NeuroVision 2.0

**Comparative study of supervised classification and unsupervised clustering on MNIST**  
EE5130 · Artificial Intelligence and Machine Learning · Faculty of Engineering, University of Peradeniya

[Launch the interactive exhibition](https://piyuminipunika.github.io/Neuro-Vision-MNIST/) · [Classification results](#classification) · [Clustering results](#clustering) · [Research notebooks](#research-notebooks)

Can a model recognise a handwritten digit, and can it discover the same categories without seeing digit labels? NeuroVision explores both questions using the same image collection. The CNN correctly classified **9,911 of 10,000** test images. In a separate clustering experiment, Ward linkage on HOG features achieved the highest adjusted Rand index (**0.6863**) across nine configurations.

## Explore the exhibition

- [Recognition Lab](https://piyuminipunika.github.io/Neuro-Vision-MNIST/#recognition) — Draw a digit, upload an image or select an MNIST sample. Compare predictions and inspect errors.
- [Discovery Lab](https://piyuminipunika.github.io/Neuro-Vision-MNIST/#discovery) — Explore cluster composition and switch between PCA and t-SNE views. Try assigning a new digit to a trained K-Means cluster.
- [Model Arena](https://piyuminipunika.github.io/Neuro-Vision-MNIST/#arena) — Compare performance across classifiers and clustering configurations.

Try drawing a **4** and a **9**. The classifiers predict digit labels. K-Means returns a group ID whose meaning depends on the images assigned to that group.

## Experimental design

MNIST contains 70,000 grayscale images of size 28 × 28. A seeded PyTorch split (42) divided the official training partition into 50,000 training and 10,000 validation images. The official 10,000-image test partition was reserved for evaluation.

| Representation | Features | Method |
|---|---:|---|
| Normalised pixels | 784 | Divide intensities by 255 and preserve the 2D layout for the CNN |
| Standardised pixels | 784 | Estimate per-pixel means and scales on training data |
| Classification PCA | 326 | Retain at least 95% of standardised training variance |
| Clustering PCA | 50 | Project normalised pixels onto a training-fitted basis |
| HOG | 1,296 | Nine orientation bins, 4 × 4 pixel cells, 2 × 2 cell blocks and L2-Hys normalisation |

## Classification

Each row describes one selected configuration. Precision, recall and F1 are macro averages over all ten digits. Validation and test accuracy are percentages. The remaining scores range from zero to one.

| Classifier | Input | Validation | Test | Precision | Recall | F1 | Errors |
|---|---|---:|---:|---:|---:|---:|---:|
| [CNN-03](results/independent_test/CNN-03_test_confusion_matrix.png) | Raw image | 98.95% | 99.11% | 0.9911 | 0.9910 | 0.9910 | 89 |
| [SVM-03](results/independent_test/SVM-03_test_confusion_matrix.png) | HOG | 98.98% | 99.05% | 0.9906 | 0.9905 | 0.9905 | 95 |
| [MLP-06](results/independent_test/MLP-06_test_confusion_matrix.png) | Raw | 97.77% | 98.06% | 0.9806 | 0.9805 | 0.9805 | 194 |
| [LR-HOG](results/independent_test/LR-HOG_test_confusion_matrix.png) | HOG | 97.80% | 98.06% | 0.9806 | 0.9805 | 0.9805 | 194 |
| [RF-03](results/independent_test/RF-03_test_confusion_matrix.png) | HOG | 97.36% | 97.59% | 0.9758 | 0.9757 | 0.9757 | 241 |
| [KNN-03](results/independent_test/KNN-03_test_confusion_matrix.png) | HOG | 97.40% | 97.30% | 0.9735 | 0.9727 | 0.9730 | 270 |

Each classifier ID links to its test confusion matrix. [Download the comparison table](results/independent_test/supervised_test_comparison.csv) or [inspect per-digit reports](results/independent_test/).

**Accuracy and cost.** The HOG SVM led validation by 0.03 percentage points. On test images the CNN made six fewer errors. The small difference warrants caution when ranking these models. The MLP and HOG logistic regression both classified 98.06% correctly, but the MLP avoided HOG extraction. The recorded CPU prediction times exclude feature extraction and measure batch throughput. Browser latency is a separate measurement.

**Feature choice.** With the same logistic regression settings, HOG increased validation accuracy from 91.78% to 97.80%. PCA retained 91.77% accuracy with 458 fewer dimensions. The raw-pixel and HOG random forests also differed in maximum tree depth, so their accuracy difference cannot be attributed to features alone.

## Clustering

### Comparing nine configurations on the same 3,000 images

Clustering used no digit labels during fitting. The training-subset silhouette score guided linkage and covariance choices, with convergence required for Gaussian mixtures. Each configuration then formed ten clusters independently on the validation and test subsets. These are **transductive** results because the clustering algorithms fitted the displayed test images themselves.

| Features | Method | Silhouette | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|
| Raw | K-Means | 0.0645 | 0.3654 | 0.4980 | 0.5970 |
| Raw | Average linkage | 0.0527 | 0.0435 | 0.2224 | 0.2180 |
| Raw | GMM (spherical) | 0.0526 | 0.4001 | 0.5112 | 0.6040 |
| PCA-50 | K-Means | 0.0907 | 0.3848 | 0.5163 | 0.5997 |
| PCA-50 | Ward linkage | 0.0645 | 0.5257 | 0.6700 | 0.6977 |
| PCA-50 | GMM (full) | 0.0840 | 0.5256 | 0.6403 | 0.6807 |
| HOG | K-Means | 0.0606 | 0.5636 | 0.6670 | 0.7003 |
| HOG | Ward linkage | 0.0527 | 0.6863 | 0.7871 | 0.7987 |
| HOG | GMM (spherical) | 0.0506 | 0.5726 | 0.6747 | 0.7547 |

**Compactness and digit identity can disagree.** On HOG, K-Means scored higher on silhouette, while Ward linkage aligned more closely with the digit labels. Silhouette measures geometric separation. Adjusted Rand index (ARI) and normalised mutual information (NMI) compare assignments with known labels after fitting. Purity counts the fraction of images belonging to their cluster’s majority class.

[Subset results](results/UL_final_comparison/test_transductive_comparison.csv) · [Protocol and limitations](results/UL_final_comparison/methodology.json)

### Assigning unseen images with frozen K-Means

These models were fitted on training data and selected using validation ARI. All 10,000 test images were assigned to existing centroids. The number of clusters differs across configurations, so the table cannot isolate the effect of feature choice.

| Model | Features | Clusters | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|
| KM-03 | Raw | 8 | 0.4052 | 0.5151 | 0.5832 |
| KM-07 | PCA-50 | 8 | 0.4045 | 0.5140 | 0.5831 |
| KM-14 | HOG | 10 | 0.5878 | 0.6691 | 0.7322 |

Only KM-14 assigns new images in the browser. The 2D maps use raw image pixels for visualisation and overlay saved cluster assignments. Distances in these projections can differ from those used during clustering.

[Frozen K-Means results](results/UL_final_comparison/full_kmeans_independent_test.csv) · [Representative digits](results/UL_final_comparison/KM-14_representatives.png)

## Research notebooks

| Notebook | Main task | Colab |
|---|---|---|
| [01_Data_Preparation](notebooks/01_Data_Preparation.ipynb) | Data quality, split and feature engineering | [Open](https://colab.research.google.com/github/piyuminipunika/Neuro-Vision-MNIST/blob/main/notebooks/01_Data_Preparation.ipynb) |
| [02_Supervised_ML](notebooks/02_Supervised_ML.ipynb) | Logistic regression, random forests and SVMs | [Open](https://colab.research.google.com/github/piyuminipunika/Neuro-Vision-MNIST/blob/main/notebooks/02_Supervised_ML.ipynb) |
| [03_Deep_Learning](notebooks/03_Deep_Learning.ipynb) | MLP experiments and CNN baseline architecture | [Open](https://colab.research.google.com/github/piyuminipunika/Neuro-Vision-MNIST/blob/main/notebooks/03_Deep_Learning.ipynb) |
| [04_Unsupervised_Learning](notebooks/04_Unsupervised_Learning.ipynb) | K-Means and feature comparisons | [Open](https://colab.research.google.com/github/piyuminipunika/Neuro-Vision-MNIST/blob/main/notebooks/04_Unsupervised_Learning.ipynb) |
| [04_Unsupervised_Learning_Continuation](notebooks/04_Unsupervised_Learning_Continuation.ipynb) | Hierarchical clustering, Gaussian mixtures and evaluation | [Open](https://colab.research.google.com/github/piyuminipunika/Neuro-Vision-MNIST/blob/main/notebooks/04_Unsupervised_Learning_Continuation.ipynb) |
| [05_Supervised_Test_Evaluation](notebooks/05_Supervised_Test_Evaluation.ipynb) | Independent classification test evaluation | [Open](https://colab.research.google.com/github/piyuminipunika/Neuro-Vision-MNIST/blob/main/notebooks/05_Supervised_Test_Evaluation.ipynb) |
| [06_Browser_Model_Export](notebooks/06_Browser_Model_Export.ipynb) | ONNX conversion and reference checks | [Open](https://colab.research.google.com/github/piyuminipunika/Neuro-Vision-MNIST/blob/main/notebooks/06_Browser_Model_Export.ipynb) |

## Run locally

Clone the repository and start an HTTP server from its root. The website uses the supplied ONNX models and result files. Training is unnecessary for the demo.

```bash
git clone https://github.com/piyuminipunika/Neuro-Vision-MNIST.git
cd Neuro-Vision-MNIST
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). On Windows, use `py` in place of `python3` or run `START_WINDOWS.bat`.

**Offline exhibition.** While connected to the internet, run `python3 tools/prepare_offline.py` from the repository root. It downloads ONNX Runtime Web 1.22.0 into `vendor/`. Start the server, disconnect from the internet and verify sample predictions before the exhibition. Without local runtime files, the site uses jsDelivr.

## Reproducibility and limitations

- **Experiment files.** [notebooks/](notebooks/) contains the source notebooks. [results/](results/) contains saved metrics and figures. [models/](models/) contains browser exports. [assets/](assets/) contains samples and display data. [tools/](tools/) contains projection and offline setup scripts.
- **Training environment.** Start with [requirements.txt](requirements.txt) and review the notebook setup cells. The original Colab workflow uses `/content/drive/MyDrive/EE5130_MNIST_Project`. Run the preparation notebook before training and the clustering continuation after the first clustering notebook. Check paths before rerunning cells that write models or logs.
- **Historical results.** The repository does not include all intermediate arrays, original checkpoints or complete training code for CNN-03 and KNN-03. Exact regeneration of every historical score requires these additional materials. LR-HOG was reconstructed from saved training features and checked against validation performance before testing.
- **Browser verification.** Five classifiers and one K-Means export are packaged. The k-NN export disagreed with one of 128 reference predictions and is excluded from live inference. The browser checks HOG features on 128 reference images and runs eight model-specific prediction checks before use. See the [export report](export_report.csv) and [model manifest](manifest.json).
- **CNN figures.** The [original Part A training curves](assets/original-cnn/cnn_learning_source.txt) and error examples belong to a separate record. They should not be presented as the training history of CNN-03.
- **Visualisations.** Run `python3 tools/generate_projections.py` and `python3 tools/generate_tsne.py` to regenerate the display maps. These scripts do not retrain classifiers or select clustering settings.

## Team Contributions

| Team member | Registration number | Contribution |
| --- | --- | --- |
| U. V. P. Nipunika | E/22/258 | Implemented and evaluated supervised classifiers, including classical machine learning models, an MLP and a CNN. Compared test accuracy, prediction time and classification errors. |
| C. K. Samarasekara | E/22/345 | Developed the interactive NeuroVision website and conducted unsupervised learning experiments using K-Means, Gaussian mixture models and hierarchical clustering. |
| V. L. Mudalige | E/22/238 |	Technical report preparation and documentation. |
| G. D. R. I. Wimalarathne | E/22/447 | 	Technical report preparation and documentation. |


## References

- [MNIST dataset via torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
- [Scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) and [clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)
- [Scikit-image HOG implementation](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog)
- [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
