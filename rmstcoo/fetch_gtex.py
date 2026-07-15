# rmstcoo/fetch_gtex.py
import os
import urllib.request
import pandas as pd

# GTEx v8 median gene TPM per tissue (public summary; no controlled access).
URL = ("https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/"
       "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz")
# data/ is gitignored (repo convention research/paper-*/data/); raw data lives there.
RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "gtex_median_tpm.gct.gz")


def fetch():
    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    if not os.path.exists(RAW):
        urllib.request.urlretrieve(URL, RAW)
    df = pd.read_csv(RAW, sep="\t", skiprows=2)  # cols: Name, Description, <tissues...>
    return df


if __name__ == "__main__":
    df = fetch()
    print("shape:", df.shape)
    print("first cols:", list(df.columns[:4]))
    want = ["RMST", "KCNQ1OT1", "PECAM1", "CDH5", "VWF", "ALB", "EPCAM"]
    print(df[df["Description"].isin(want)][["Name", "Description"]].to_string(index=False))
