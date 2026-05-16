import pandas as pd
from scipy import stats

class GeneSignaturer:
    """
    Tümör ve Normal örnekleri karşılaştırarak hastalık imzasını belirler.
    """
    def __init__(self, p_threshold=0.05):
        self.p_threshold = p_threshold

    def find_differential_genes(self, expression_df, metadata_df):
        """
        Tümör vs Normal karşılaştırması yapar.
        """
        print("\n[Analysis] Starting Differential Expression Analysis...")
        
        # 1. Örnekleri Gruplandır
        tumor_samples = metadata_df[metadata_df['sample_type'] == 'tumor'].index
        normal_samples = metadata_df[metadata_df['sample_type'] == 'normal'].index
        
        results = []

        # 2. Her Gen İçin İstatistiksel Test Uygula
        for gene in expression_df.index:
            tumor_vals = expression_df.loc[gene, tumor_samples]
            normal_vals = expression_df.loc[gene, normal_samples]
            
            # T-test uygula (Senior not: Gerçek projede DESeq2 tercih edilir ama MVP için scipy idealdir)
            t_stat, p_val = stats.ttest_ind(tumor_vals, normal_vals)
            
            # Fold Change hesapla (Tümör / Normal)
            fold_change = tumor_vals.mean() - normal_vals.mean()
            
            results.append({
                'gene': gene,
                'log2FoldChange': fold_change,
                'p_value': p_val
            })
            
        return pd.DataFrame(results).set_index('gene')