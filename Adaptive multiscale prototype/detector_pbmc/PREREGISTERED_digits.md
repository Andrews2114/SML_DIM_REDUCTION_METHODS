# Pre-registration: digits with one rare class (written before running)
Data: sklearn digits (1797 x 64), standardised, PCA-30. Rare digit r in {4, 8, 9}: keep 8 random images of r, drop the other r images. 2 subsets per r, 3 seeds.
Policies: single perplexity {5,10,30,100,200}; GT = rare images T=5, all others T=100 (variable perplexity, no mixing); GT2 = rare 5, others 30;
D2b = mutual-10NN component size rule exactly as pre-registered earlier (no retuning): m<=2 ->200, 3..50 -> max(5,m/2), >50 -> min(200,m/2).
Metrics: rare_purity = mean fraction of the 7 map-neighbours of a kept rare image that are also kept rare images;
glob = Spearman of class-centroid distances (other 9 classes), map vs PCA-30; acc = 5-fold kNN15 accuracy on non-rare classes; trust@15.
Success for the idea: GT beats the best single perplexity on rare_purity with glob within 0.03 of that perplexity (or vice versa), in >= 5 of 6 (r, subset) cells. Detector success: D2b matches GT.
