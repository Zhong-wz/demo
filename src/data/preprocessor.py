# src/data/preprocessor.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer, KNNImputer
from typing import Tuple, Optional, List, Dict, Any  # 添加这行
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = None
        self.imputer = None
        
    def check_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """检查缺失值"""
        missing_info = pd.DataFrame({
            'column': df.columns,
            'missing_count': df.isnull().sum().values,
            'missing_percentage': (df.isnull().sum() / len(df) * 100).values
        })
        return missing_info.sort_values('missing_percentage', ascending=False)
    
    def handle_missing_values(self, df: pd.DataFrame, method: str = 'knn') -> pd.DataFrame:
        """处理缺失值"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if method == 'mean':
            imputer = SimpleImputer(strategy='mean')
        elif method == 'median':
            imputer = SimpleImputer(strategy='median')
        elif method == 'knn':
            imputer = KNNImputer(n_neighbors=5)
        else:
            raise ValueError(f"Unknown imputation method: {method}")
        
        df_numeric = df[numeric_cols].copy()
        df_imputed = pd.DataFrame(
            imputer.fit_transform(df_numeric),
            columns=numeric_cols,
            index=df.index
        )
        
        # 合并非数值列
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
        result_df = pd.concat([df[non_numeric_cols], df_imputed], axis=1)
        
        self.imputer = imputer
        return result_df
    
    def detect_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
        """检测异常值"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_info = []
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                
            outlier_info.append({
                'column': col,
                'outlier_count': len(outliers),
                'outlier_percentage': len(outliers) / len(df) * 100
            })
        
        return pd.DataFrame(outlier_info)
    
    def scale_data(self, df: pd.DataFrame, method: str = 'standard') -> pd.DataFrame:
        """数据标准化"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        df_scaled = df.copy()
        df_scaled[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        
        self.scaler = scaler
        return df_scaled
    
    def log_transform(self, df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
        """对数变换（用于处理偏态分布）"""
        df_transformed = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            # 确保所有值为正
            if df[col].min() <= 0:
                shift = abs(df[col].min()) + 1
                df_transformed[col] = np.log(df[col] + shift)
            else:
                df_transformed[col] = np.log(df[col])
        
        return df_transformed
    
    def prepare_analysis_data(self, df: pd.DataFrame, target_column: str = None) -> Tuple:
        """准备分析数据"""
        # 分离特征和标识
        id_cols = ['城市', '年份', '城市代码']
        feature_cols = [col for col in df.columns if col not in id_cols]
        
        if target_column and target_column in df.columns:
            feature_cols.remove(target_column)
            X = df[feature_cols].select_dtypes(include=[np.number])
            y = df[target_column]
        else:
            X = df[feature_cols].select_dtypes(include=[np.number])
            y = None
        
        return X, y, id_cols