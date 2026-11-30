# v2 results: larger, heterogeneous hierarchical Gaussian test

n = 4200 (sub-cluster sizes 150 / 300 / 600 in super-clusters 1 / 2 / 3), d = 30, perplexities <= 200, 5 seeds.

fine_acc = fine-cluster kNN accuracy in the map; sep = between-super / within-super centroid distance.


## gap ratio r = 1.5

| policy | fine_acc | s.e. | sep | fine_acc super1 (150/sub) | super2 (300) | super3 (600) |
|---|---|---|---|---|---|---|
| S10 | 0.835 | 0.012 | 2.59 | 0.808 | 0.851 | 0.833 |
| S30 | 0.862 | 0.012 | 3.22 | 0.846 | 0.872 | 0.862 |
| S50 | 0.876 | 0.010 | 3.91 | 0.868 | 0.887 | 0.873 |
| S100 | 0.891 | 0.010 | 4.69 | 0.887 | 0.905 | 0.885 |
| S150 | 0.895 | 0.010 | 4.76 | 0.885 | 0.907 | 0.892 |
| S200 | 0.894 | 0.011 | 4.77 | 0.883 | 0.903 | 0.893 |
| MS-E{10,100} | 0.881 | 0.011 | 4.62 | 0.880 | 0.892 | 0.877 |
| MS-E{30,200} | 0.892 | 0.010 | 4.55 | 0.887 | 0.902 | 0.888 |
| MS-U{30,200} | 0.872 | 0.011 | 3.90 | 0.860 | 0.886 | 0.868 |
| MS-E{10,50,200} | 0.891 | 0.011 | 4.51 | 0.888 | 0.904 | 0.885 |

Frontier test (excess fine_acc over interpolated single-perplexity curve at the same sep, paired by seed):

- MS-E{10,100}: sep outside single-perplexity range in 1/5 seeds (test on 4 seeds): excess -0.0066 +/- 0.0037
- MS-E{30,200}: excess +0.0039 +/- 0.0022 (s.e.); positive in 4/5 seeds
- MS-U{30,200}: excess -0.0032 +/- 0.0019 (s.e.); positive in 1/5 seeds
- MS-E{10,50,200}: excess +0.0022 +/- 0.0024 (s.e.); positive in 3/5 seeds

## gap ratio r = 6.0

| policy | fine_acc | s.e. | sep | fine_acc super1 (150/sub) | super2 (300) | super3 (600) |
|---|---|---|---|---|---|---|
| S10 | 0.838 | 0.015 | 2.62 | 0.817 | 0.863 | 0.830 |
| S30 | 0.869 | 0.008 | 3.80 | 0.857 | 0.889 | 0.862 |
| S50 | 0.882 | 0.009 | 5.68 | 0.874 | 0.903 | 0.873 |
| S100 | 0.897 | 0.008 | 7.79 | 0.897 | 0.912 | 0.888 |
| S150 | 0.901 | 0.008 | 9.55 | 0.894 | 0.915 | 0.896 |
| S200 | 0.902 | 0.008 | 10.59 | 0.894 | 0.913 | 0.898 |
| MS-E{10,100} | 0.891 | 0.007 | 7.36 | 0.889 | 0.909 | 0.883 |
| MS-E{30,200} | 0.901 | 0.008 | 9.75 | 0.896 | 0.918 | 0.894 |
| MS-U{30,200} | 0.879 | 0.009 | 6.31 | 0.870 | 0.902 | 0.870 |
| MS-E{10,50,200} | 0.896 | 0.008 | 9.40 | 0.891 | 0.919 | 0.886 |

Frontier test (excess fine_acc over interpolated single-perplexity curve at the same sep, paired by seed):

- MS-E{10,100}: excess -0.0013 +/- 0.0015 (s.e.); positive in 3/5 seeds
- MS-E{30,200}: excess +0.0005 +/- 0.0004 (s.e.); positive in 4/5 seeds
- MS-U{30,200}: excess -0.0074 +/- 0.0023 (s.e.); positive in 0/5 seeds
- MS-E{10,50,200}: excess -0.0043 +/- 0.0011 (s.e.); positive in 0/5 seeds

## gap ratio r = 12.0

| policy | fine_acc | s.e. | sep | fine_acc super1 (150/sub) | super2 (300) | super3 (600) |
|---|---|---|---|---|---|---|
| S10 | 0.843 | 0.011 | 2.55 | 0.818 | 0.864 | 0.839 |
| S30 | 0.870 | 0.009 | 3.82 | 0.855 | 0.890 | 0.864 |
| S50 | 0.879 | 0.009 | 5.60 | 0.872 | 0.901 | 0.870 |
| S100 | 0.896 | 0.009 | 7.89 | 0.891 | 0.913 | 0.889 |
| S150 | 0.900 | 0.007 | 9.48 | 0.892 | 0.917 | 0.894 |
| S200 | 0.902 | 0.009 | 10.76 | 0.897 | 0.916 | 0.897 |
| MS-E{10,100} | 0.890 | 0.009 | 7.35 | 0.887 | 0.908 | 0.881 |
| MS-E{30,200} | 0.899 | 0.007 | 9.71 | 0.892 | 0.916 | 0.892 |
| MS-U{30,200} | 0.882 | 0.009 | 6.43 | 0.879 | 0.903 | 0.871 |
| MS-E{10,50,200} | 0.898 | 0.008 | 9.25 | 0.893 | 0.917 | 0.889 |

Frontier test (excess fine_acc over interpolated single-perplexity curve at the same sep, paired by seed):

- MS-E{10,100}: excess -0.0018 +/- 0.0031 (s.e.); positive in 3/5 seeds
- MS-E{30,200}: excess -0.0002 +/- 0.0015 (s.e.); positive in 2/5 seeds
- MS-U{30,200}: excess -0.0028 +/- 0.0018 (s.e.); positive in 1/5 seeds
- MS-E{10,50,200}: excess -0.0021 +/- 0.0017 (s.e.); positive in 2/5 seeds