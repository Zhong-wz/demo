# src/models/pca_analyzer.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from scipy import stats
from kneed import KneeLocator
import warnings
warnings.filterwarnings('ignore')

class PCAAnalyzer:
    """主成分分析器"""
    
    def __init__(self, n_components: int = None, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.pca = None
        self.scaler = StandardScaler()
        self.explained_variance_ratio_ = None
        self.components_ = None
        
    def check_assumptions(self, X: pd.DataFrame) -> dict:
        """检查PCA适用性假设"""
        results = {}
        
        # 1. KMO检验
        kmo_all, kmo_model = calculate_kmo(X)
        results['kmo_value'] = kmo_model
        
        # 2. Bartlett球形检验
        chi_square_value, p_value = calculate_bartlett_sphericity(X)
        results['bartlett_chi_square'] = chi_square_value
        results['bartlett_p_value'] = p_value
        
        # 3. 相关性矩阵检查
        corr_matrix = X.corr()
        results['correlation_matrix'] = corr_matrix
        
        # 4. 变量共同度
        fa = FactorAnalyzer(n_factors=len(X.columns), rotation=None)
        fa.fit(X)
        communalities = fa.get_communalities()
        results['communalities'] = pd.Series(communalities, index=X.columns)
        
        return results
    
    def determine_n_components(self, X: pd.DataFrame) -> int:
        """确定主成分数量"""
        # 标准化数据
        X_scaled = self.scaler.fit_transform(X)
        
        # 方法1: 特征值大于1（Kaiser准则）
        pca_temp = PCA()
        pca_temp.fit(X_scaled)
        eigenvalues = pca_temp.explained_variance_
        n_by_kaiser = sum(eigenvalues > 1)
        
        # 方法2: 累计方差贡献率≥85%
        cumulative_variance = np.cumsum(pca_temp.explained_variance_ratio_)
        n_by_variance = np.where(cumulative_variance >= 0.85)[0][0] + 1
        
        # 方法3: 碎石图拐点法
        differences = np.diff(eigenvalues)
        knee_locator = KneeLocator(
            range(1, len(eigenvalues) + 1),
            eigenvalues,
            curve='convex',
            direction='decreasing'
        )
        n_by_elbow = knee_locator.elbow
        
        print(f"Kaiser准则建议成分数: {n_by_kaiser}")
        print(f"方差贡献率≥85%建议成分数: {n_by_variance}")
        print(f"碎石图拐点建议成分数: {n_by_elbow}")
        
        # 综合选择
        suggestions = [n for n in [n_by_kaiser, n_by_variance, n_by_elbow] if n is not None]
        if suggestions:
            self.n_components = int(np.median(suggestions))
        else:
            self.n_components = min(5, X.shape[1])
        
        print(f"最终选择主成分数: {self.n_components}")
        return self.n_components
    
    def fit(self, X: pd.DataFrame) -> 'PCAAnalyzer':
        """训练PCA模型"""
        if self.n_components is None:
            self.n_components = self.determine_n_components(X)
        
        X_scaled = self.scaler.fit_transform(X)
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        self.pca.fit(X_scaled)
        
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self.components_ = self.pca.components_
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """转换数据"""
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        
        # 创建DataFrame
        pca_columns = [f'PC{i+1}' for i in range(self.n_components)]
        return pd.DataFrame(X_pca, columns=pca_columns, index=X.index)
    
    def get_component_loadings(self, X: pd.DataFrame) -> pd.DataFrame:
        """获取因子载荷矩阵"""
        loadings = self.components_.T * np.sqrt(self.pca.explained_variance_)
        
        # 创建DataFrame
        pca_columns = [f'PC{i+1}' for i in range(self.n_components)]
        loadings_df = pd.DataFrame(
            loadings,
            index=X.columns,
            columns=pca_columns
        )
        
        return loadings_df
    
    def plot_scree(self, save_path: str = None):
        """绘制碎石图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # 碎石图
        eigenvalues = self.pca.explained_variance_
        ax1.plot(range(1, len(eigenvalues) + 1), eigenvalues, 'bo-', linewidth=2)
        ax1.axhline(y=1, color='r', linestyle='--')
        ax1.set_title('Scree Plot')
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Eigenvalue')
        ax1.grid(True, alpha=0.3)
        
        # 累计方差贡献率
        cumulative_variance = np.cumsum(self.explained_variance_ratio_)
        ax2.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'go-', linewidth=2)
        ax2.axhline(y=0.85, color='r', linestyle='--')
        ax2.set_title('Cumulative Explained Variance')
        ax2.set_xlabel('Number of Principal Components')
        ax2.set_ylabel('Cumulative Explained Variance Ratio')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"碎石图已保存到: {save_path}")
        
        plt.show()
    
    def plot_biplot(self, X: pd.DataFrame, labels: pd.Series = None, 
                   save_path: str = None):
        """绘制双标图"""
        # 获取PCA得分和载荷
        X_pca = self.transform(X)
        loadings = self.get_component_loadings(X)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 绘制样本点
        scatter = ax.scatter(X_pca.iloc[:, 0], X_pca.iloc[:, 1], 
                           alpha=0.7, edgecolors='k', s=100)
        
        if labels is not None:
            # 添加标签
            for i, label in enumerate(labels):
                ax.annotate(label, (X_pca.iloc[i, 0], X_pca.iloc[i, 1]),
                          xytext=(5, 5), textcoords='offset points',
                          fontsize=9)
        
        # 绘制变量箭头
        scale = 1.5  # 调整箭头长度
        for i, var in enumerate(loadings.index):
            ax.arrow(0, 0, loadings.iloc[i, 0] * scale, 
                    loadings.iloc[i, 1] * scale,
                    head_width=0.05, head_length=0.05, 
                    fc='red', ec='red', alpha=0.7)
            ax.text(loadings.iloc[i, 0] * scale * 1.15,
                   loadings.iloc[i, 1] * scale * 1.15,
                   var, color='red', fontsize=11,
                   ha='center', va='center')
        
        # 设置坐标轴
        ax.set_xlabel(f'PC1 ({self.explained_variance_ratio_[0]:.2%})')
        ax.set_ylabel(f'PC2 ({self.explained_variance_ratio_[1]:.2%})')
        ax.set_title('PCA Biplot')
        ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.3)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"双标图已保存到: {save_path}")
        
        plt.show()
    
    def get_component_interpretation(self, X: pd.DataFrame, threshold: float = 0.5) -> dict:
        """解释主成分含义"""
        loadings = self.get_component_loadings(X)
        
        interpretation = {}
        for pc in loadings.columns:
            # 获取绝对值大于阈值的变量
            significant_vars = loadings[abs(loadings[pc]) > threshold][pc]
            
            # 按载荷大小排序
            significant_vars = significant_vars.sort_values(key=abs, ascending=False)
            
            # 解释主成分
            if len(significant_vars) > 0:
                interpretation[pc] = {
                    'significant_variables': significant_vars,
                    'positive_loading_vars': significant_vars[significant_vars > 0].index.tolist(),
                    'negative_loading_vars': significant_vars[significant_vars < 0].index.tolist(),
                    'interpretation': self._interpret_component(significant_vars)
                }
        
        return interpretation
    
    def _interpret_component(self, variables: pd.Series) -> str:
        """解释主成分含义"""
        positive_vars = [v for v, val in variables.items() if val > 0]
        negative_vars = [v for v, val in variables.items() if val < 0]
        
        # 根据变量名判断主成分含义
        interpretation = ""
        
        # 检查是否与数据流动相关
        data_flow_keywords = ['数据', 'API', '传输', '交易', '互联网', '带宽']
        if any(keyword in var for var in positive_vars for keyword in data_flow_keywords):
            interpretation += "数据流动驱动因子"
        
        # 检查是否与经济相关
        economic_keywords = ['GDP', '经济', '产业', '外贸', '外资']
        if any(keyword in var for var in positive_vars for keyword in economic_keywords):
            if interpretation:
                interpretation += "和"
            interpretation += "经济发展驱动因子"
        
        # 检查是否与创新相关
        innovation_keywords = ['研发', '专利', '技术', '高新', '创新']
        if any(keyword in var for var in positive_vars for keyword in innovation_keywords):
            if interpretation:
                interpretation += "和"
            interpretation += "创新能力驱动因子"
        
        if not interpretation:
            interpretation = "综合发展因子"
        
        return interpretation