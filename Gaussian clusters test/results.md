# Hierarchical Gaussian test: results

Metrics (mean over 3 seeds): fine_acc = fine-cluster kNN accuracy in the map (local); sib = fraction of sub-cluster centroids whose nearest map-neighbour sub-cluster is in the same super-cluster; sep = mean between-super / within-super centroid distance (global separation); glob = Spearman of centroid distances vs high-d.


## gap ratio r = 1.5  (high-d fine kNN acc 0.856)

| policy | fine_acc | sib | sep | glob |
|---|---|---|---|---|
| S5 | 0.768 | 1.000 | 2.688 | 0.845 |
| S10 | 0.787 | 1.000 | 2.964 | 0.882 |
| S30 | 0.827 | 1.000 | 3.427 | 0.884 |
| S100 | 0.859 | 1.000 | 3.943 | 0.904 |
| S200 | 0.854 | 1.000 | 3.596 | 0.903 |
| S300 | 0.845 | 1.000 | 3.320 | 0.919 |
| MS-E{10,100} | 0.856 | 1.000 | 3.866 | 0.899 |
| MS-E{30,300} | 0.856 | 1.000 | 3.277 | 0.891 |
| MS-U{30,300} | 0.845 | 1.000 | 3.266 | 0.909 |

- MS-E{10,100}: single perplexities matching it within tolerance on (fine_acc, sep): ['S100']

- MS-E{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): ['S100', 'S200']

- MS-U{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): ['S100', 'S200', 'S300']

## gap ratio r = 3.0  (high-d fine kNN acc 0.870)

| policy | fine_acc | sib | sep | glob |
|---|---|---|---|---|
| S5 | 0.791 | 1.000 | 2.840 | 0.554 |
| S10 | 0.811 | 1.000 | 3.330 | 0.602 |
| S30 | 0.853 | 1.000 | 4.871 | 0.698 |
| S100 | 0.886 | 1.000 | 9.711 | 0.731 |
| S200 | 0.895 | 1.000 | 12.992 | 0.859 |
| S300 | 0.876 | 1.000 | 14.155 | 0.918 |
| MS-E{10,100} | 0.873 | 1.000 | 8.967 | 0.795 |
| MS-E{30,300} | 0.886 | 1.000 | 13.035 | 0.922 |
| MS-U{30,300} | 0.876 | 1.000 | 8.573 | 0.899 |

- MS-E{10,100}: single perplexities matching it within tolerance on (fine_acc, sep): ['S100', 'S200', 'S300']

- MS-E{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): ['S200']

- MS-U{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): ['S100', 'S200', 'S300']

## gap ratio r = 6.0  (high-d fine kNN acc 0.871)

| policy | fine_acc | sib | sep | glob |
|---|---|---|---|---|
| S5 | 0.794 | 1.000 | 2.653 | 0.471 |
| S10 | 0.822 | 1.000 | 3.361 | 0.605 |
| S30 | 0.849 | 1.000 | 4.877 | 0.557 |
| S100 | 0.879 | 1.000 | 10.056 | 0.507 |
| S200 | 0.891 | 1.000 | 14.567 | 0.409 |
| S300 | 0.871 | 1.000 | 22.738 | 0.449 |
| MS-E{10,100} | 0.874 | 1.000 | 8.982 | 0.506 |
| MS-E{30,300} | 0.891 | 1.000 | 18.881 | 0.481 |
| MS-U{30,300} | 0.872 | 1.000 | 10.632 | 0.541 |

- MS-E{10,100}: single perplexities matching it within tolerance on (fine_acc, sep): ['S100', 'S200', 'S300']

- MS-E{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): NONE (above the single-perplexity frontier)

- MS-U{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): ['S200', 'S300']

## gap ratio r = 12.0  (high-d fine kNN acc 0.871)

| policy | fine_acc | sib | sep | glob |
|---|---|---|---|---|
| S5 | 0.796 | 1.000 | 2.743 | 0.598 |
| S10 | 0.810 | 1.000 | 3.353 | 0.569 |
| S30 | 0.853 | 1.000 | 4.906 | 0.552 |
| S100 | 0.885 | 1.000 | 9.878 | 0.531 |
| S200 | 0.887 | 1.000 | 14.713 | 0.437 |
| S300 | 0.877 | 1.000 | 22.271 | 0.391 |
| MS-E{10,100} | 0.872 | 1.000 | 9.095 | 0.596 |
| MS-E{30,300} | 0.876 | 1.000 | 19.358 | 0.448 |
| MS-U{30,300} | 0.869 | 1.000 | 10.426 | 0.638 |

- MS-E{10,100}: single perplexities matching it within tolerance on (fine_acc, sep): ['S100', 'S200', 'S300']

- MS-E{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): ['S300']

- MS-U{30,300}: single perplexities matching it within tolerance on (fine_acc, sep): ['S200', 'S300']