# src/models/factor_analyzer.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class FactorAnalysis:
    """因子分析"""
    
    def __init__(self, n_factors: int = None, rotation: str = 'varimax', method: str = 'ml'):
        """
        初始化因子分析器
        
        参数:
        n_factors: 因子数量，如果为None则自动确定
        rotation: 旋转方法，可选'varimax'、'promax'、'oblimin'等
        method: 因子提取方法，可选'ml'(最大似然)、'principal'(主成分)等
        """
        self.n_factors = n_factors
        self.rotation = rotation
        self.method = method
        self.fa = None
        self.scaler = StandardScaler()
        
    def determine_n_factors(self, X: pd.DataFrame) -> int:
        """确定因子数量"""
        print("确定因子数量...")
        
        # 方法1: 特征值大于1
        fa_temp = FactorAnalyzer(n_factors=X.shape[1], rotation=None)
        fa_temp.fit(X)
        eigenvalues = fa_temp.get_eigenvalues()[0]
        n_by_eigenvalue = sum(eigenvalues > 1)
        
        # 方法2: 平行分析
        n_by_parallel = self._parallel_analysis(X)
        
        # 方法3: 碎石图
        n_by_scree = self._scree_test(eigenvalues)
        
        print(f"特征值>1建议因子数: {n_by_eigenvalue}")
        print(f"平行分析建议因子数: {n_by_parallel}")
        print(f"碎石图建议因子数: {n_by_scree}")
        
        # 综合选择
        suggestions = [n for n in [n_by_eigenvalue, n_by_parallel, n_by_scree] if n is not None]
        if suggestions:
            self.n_factors = int(np.median(suggestions))
        else:
            self.n_factors = min(3, X.shape[1])
        
        print(f"最终选择因子数: {self.n_factors}")
        return self.n_factors
    
    def _parallel_analysis(self, X: pd.DataFrame, n_iterations: int = 100) -> int:
        """平行分析"""
        n_samples, n_features = X.shape
        
        # 计算原始数据的特征值
        fa_temp = FactorAnalyzer(n_factors=n_features, rotation=None)
        fa_temp.fit(X)
        eigenvalues_original = fa_temp.get_eigenvalues()[0]
        
        # 生成随机数据的特征值
        eigenvalues_random = []
        for _ in range(n_iterations):
            # 生成随机数据（保持原始数据的分布）
            random_data = np.random.normal(0, 1, size=(n_samples, n_features))
            fa_random = FactorAnalyzer(n_factors=n_features, rotation=None)
            fa_random.fit(random_data)
            eigenvalues_random.append(fa_random.get_eigenvalues()[0])
        
        eigenvalues_random_mean = np.mean(eigenvalues_random, axis=0)
        
        # 比较原始特征值和随机特征值
        n_factors = sum(eigenvalues_original > eigenvalues_random_mean)
        return n_factors
    
    def _scree_test(self, eigenvalues: np.ndarray) -> int:
        """碎石图测试"""
        # 寻找拐点
        differences = np.diff(eigenvalues)
        
        if len(differences) > 1:
            # 计算相对差异
            relative_differences = []
            for i in range(len(differences) - 1):
                if differences[i+1] != 0:
                    relative_differences.append(differences[i] / differences[i+1])
                else:
                    relative_differences.append(0)
            
            if relative_differences:
                # 寻找最大相对差异的索引
                max_index = np.argmax(relative_differences)
                n_factors = max_index + 2  # +2是因为我们从第二个点开始
                return min(n_factors, len(eigenvalues))
        
        return None
    
    def fit(self, X: pd.DataFrame) -> 'FactorAnalysis':
        """训练因子分析模型"""
        print(f"训练因子分析模型...")
        print(f"旋转方法: {self.rotation}")
        print(f"提取方法: {self.method}")
        
        if self.n_factors is None:
            self.n_factors = self.determine_n_factors(X)
        
        # 标准化数据
        X_scaled = self.scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # 训练因子分析模型
        # FactorAnalyzer 没有 random_state 参数
        self.fa = FactorAnalyzer(
            n_factors=self.n_factors, 
            rotation=self.rotation,
            method=self.method
        )
        self.fa.fit(X_scaled_df)
        
        print("因子分析模型训练完成")
        return self
    
    def get_factor_loadings(self, X: pd.DataFrame) -> pd.DataFrame:
        """获取因子载荷矩阵"""
        if self.fa is None:
            self.fit(X)
        
        loadings = self.fa.loadings_
        
        # 创建DataFrame
        factor_columns = [f'因子{i+1}' for i in range(self.n_factors)]
        loadings_df = pd.DataFrame(
            loadings,
            index=X.columns,
            columns=factor_columns
        )
        
        return loadings_df
    
    def get_communalities(self) -> pd.Series:
        """获取变量共同度"""
        if self.fa is None:
            raise ValueError("必须先调用fit方法训练模型")
        
        return pd.Series(self.fa.get_communalities(), 
                        index=self.fa.loadings_.index)
    
    def get_variance_explained(self) -> pd.DataFrame:
        """获取方差解释表"""
        if self.fa is None:
            raise ValueError("必须先调用fit方法训练模型")
        
        variance = self.fa.get_factor_variance()
        variance_df = pd.DataFrame(
            variance,
            index=['SS载荷', '方差比例', '累计方差'],
            columns=[f'因子{i+1}' for i in range(self.n_factors)]
        )
        
        return variance_df
    
    def get_factor_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        """获取因子得分"""
        if self.fa is None:
            self.fit(X)
        
        X_scaled = self.scaler.transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        factor_scores = self.fa.transform(X_scaled_df)
        
        # 创建DataFrame
        factor_columns = [f'因子{i+1}' for i in range(self.n_factors)]
        return pd.DataFrame(factor_scores, columns=factor_columns, index=X.index)
    
    def interpret_factors(self, X: pd.DataFrame, threshold: float = 0.5) -> dict:
        """解释因子含义"""
        if self.fa is None:
            self.fit(X)
        
        loadings = self.get_factor_loadings(X)
        
        interpretation = {}
        for factor in loadings.columns:
            # 获取绝对值大于阈值的变量
            significant_vars = loadings[abs(loadings[factor]) > threshold][factor]
            
            # 按载荷大小排序
            significant_vars = significant_vars.sort_values(key=abs, ascending=False)
            
            if len(significant_vars) > 0:
                # 解释因子
                factor_name = self._name_factor(significant_vars)
                
                interpretation[factor] = {
                    'name': factor_name,
                    'significant_variables': significant_vars,
                    'positive_loading_vars': significant_vars[significant_vars > 0].index.tolist(),
                    'negative_loading_vars': significant_vars[significant_vars < 0].index.tolist(),
                    'interpretation': self._generate_interpretation(significant_vars, factor_name)
                }
        
        return interpretation
    
    def _name_factor(self, variables: pd.Series) -> str:
        """为因子命名"""
        positive_vars = [v for v, val in variables.items() if val > 0]
        
        # 如果没有正载荷变量，则查看所有变量
        if len(positive_vars) == 0:
            all_vars = variables.index.tolist()
            if all_vars:
                top_var = all_vars[0]
            else:
                return "综合因子"
        else:
            top_var = positive_vars[0]
        
        # 根据变量名判断因子类型
        var_str = str(top_var)
        
        if any(keyword in var_str for keyword in ['数据', 'API', '传输', '交易', '互联网', '带宽']):
            return "数据流动因子"
        elif any(keyword in var_str for keyword in ['GDP', '经济', '产业', '外贸', '外资']):
            return "经济发展因子"
        elif any(keyword in var_str for keyword in ['研发', '专利', '技术', '高新', '创新']):
            return "创新驱动因子"
        elif any(keyword in var_str for keyword in ['基站', '算力', '物联网']):
            return "基础设施因子"
        elif any(keyword in var_str for keyword in ['外贸', '外资']):
            return "对外开放因子"
        else:
            return "综合发展因子"
    
    def _generate_interpretation(self, variables: pd.Series, factor_name: str) -> str:
        """生成因子解释"""
        positive_vars = [v for v, val in variables.items() if val > 0]
        negative_vars = [v for v, val in variables.items() if val < 0]
        
        interpretation = f"{factor_name}主要反映了"
        
        if positive_vars:
            # 取前3个变量
            var_names = []
            for var in positive_vars[:3]:
                # 简化变量名
                if '_' in var:
                    var_names.append(var.split('_')[0])
                else:
                    var_names.append(var)
            interpretation += f" {', '.join(var_names)}"
            
            if len(positive_vars) > 3:
                interpretation += f" 等{len(positive_vars)}个指标"
        
        if negative_vars:
            interpretation += f"的正向影响"
            var_names = []
            for var in negative_vars[:2]:
                if '_' in var:
                    var_names.append(var.split('_')[0])
                else:
                    var_names.append(var)
            interpretation += f"和 {', '.join(var_names)}"
            
            if len(negative_vars) > 2:
                interpretation += f" 等{len(negative_vars)}个指标的负向影响"
        else:
            interpretation += "的正向影响"
        
        interpretation += "。"
        
        return interpretation
    
    def calculate_comprehensive_index(self, X: pd.DataFrame, weights: str = 'variance') -> pd.Series:
        """计算综合评价指数"""
        if self.fa is None:
            self.fit(X)
        
        factor_scores = self.get_factor_scores(X)
        variance_explained = self.get_variance_explained()
        
        if weights == 'variance':
            # 使用方差贡献率作为权重
            weights_values = variance_explained.loc['方差比例'].values
        elif weights == 'equal':
            # 等权重
            weights_values = np.ones(self.n_factors) / self.n_factors
        else:
            raise ValueError("权重类型必须是'variance'或'equal'")
        
        # 计算加权综合得分
        comprehensive_score = (factor_scores * weights_values).sum(axis=1)
        
        # 归一化到0-100
        min_score = comprehensive_score.min()
        max_score = comprehensive_score.max()
        
        if max_score - min_score > 0:
            comprehensive_index = (comprehensive_score - min_score) / (max_score - min_score) * 100
        else:
            comprehensive_index = np.ones_like(comprehensive_score) * 50  # 如果所有值相同，设为50
        
        return pd.Series(comprehensive_index, index=X.index, name='综合指数')
    
    def plot_scree(self, X: pd.DataFrame = None, save_path: str = None):
        """绘制碎石图"""
        if self.fa is None and X is not None:
            self.fit(X)
        elif self.fa is None:
            raise ValueError("需要提供数据或先调用fit方法")
        
        # 获取特征值
        if X is not None:
            fa_temp = FactorAnalyzer(n_factors=X.shape[1], rotation=None)
            fa_temp.fit(self.scaler.transform(X))
            eigenvalues = fa_temp.get_eigenvalues()[0]
        else:
            # 如果没有新数据，使用已训练模型的特征值
            eigenvalues = self.fa.get_eigenvalues()[0]
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(eigenvalues) + 1), eigenvalues, 'bo-', linewidth=2)
        plt.axhline(y=1, color='r', linestyle='--', label='特征值=1')
        plt.xlabel('因子序号')
        plt.ylabel('特征值')
        plt.title('因子分析碎石图')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"碎石图已保存到: {save_path}")
        
        plt.show()