import numpy as np
import pandas as pd

class BioPreprocessor:
    """
    RNA-seq verilerini analiz için hazırlayan profesyonel ön işleme sınıfı.
    """
    def __init__(self):
        print("BioPreprocessor initialized.")

    def log2_normalize(self, df):
        """
        Ham count verisini log2(x + 1) dönüşümü ile normalize eder.
        Varyansı stabilize etmek için standart bir yöntemdir.
        """
        print("Applying Log2 normalization...")
        return np.log2(df + 1)

    def filter_low_expression(self, df, threshold=10):
        """
        Çok düşük ifade edilen genleri (gürültü) temizler.
        """
        print(f"Filtering genes with mean expression < {threshold}")
        return df[df.mean(axis=1) > threshold]

    def scale_data(self, df):
        """
        Genlerin ortalamasını 0, varyansını 1 yapar (Z-score).
        İlaç imza karşılaştırması için kritik adımdır.
        """
        print("Scaling data (Z-score normalization)...")
        return (df - df.mean()) / df.std()
        