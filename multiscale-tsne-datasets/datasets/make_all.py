"""Build all five datasets into data/. Usage: python -m datasets.make_all"""
from datasets import make_tiny_clusters, make_coil_digits, make_paul15, make_bonemarrow

if __name__ == "__main__":
    make_tiny_clusters.main()
    make_coil_digits.main()
    make_paul15.main()
    make_bonemarrow.main([])
