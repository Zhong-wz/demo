# src/models/cluster_analyzer.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
import warnings
warnings.filterwarnings('ignore')

class ClusterAnalyzer:
    """聚类分析器"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.best_n_clusters = None
        self.cluster_labels = None
        self.cluster_centers = None
        
    def determine_optimal_clusters(self, X: pd.DataFrame, max_clusters: int = 10) -> dict:
        """确定最优聚类数"""
        X_scaled = self.scaler.fit_transform(X)
        
        # 存储不同指标的评估结果
        results = {
            'n_clusters': list(range(2, max_clusters + 1)),
            'silhouette': [],
            'calinski_harabasz': [],
            'davies_bouldin': [],
            'wss': []  # Within-cluster sum of squares
        }
        
        for n in results['n_clusters']:
            # KMeans聚类
            kmeans = KMeans(n_clusters=n, random_state=self.random_state)
            labels = kmeans.fit_predict(X_scaled)
            
            # 计算评估指标
            if len(np.unique(labels)) > 1:
                results['silhouette'].append(silhouette_score(X_scaled, labels))
                results['calinski_harabasz'].append(calinski_harabasz_score(X_scaled, labels))
                results['davies_bouldin'].append(davies_bouldin_score(X_scaled, labels))
            else:
                results['silhouette'].append(0)
                results['calinski_harabasz'].append(0)
                results['davies_bouldin'].append(float('inf'))
            
            results['wss'].append(kmeans.inertia_)
        
        # 寻找最优聚类数
        silhouette_optimal = results['n_clusters'][np.argmax(results['silhouette'])]
        calinski_optimal = results['n_clusters'][np.argmax(results['calinski_harabasz'])]
        
        # Davies-Bouldin指数越小越好
        davies_optimal = results['n_clusters'][np.argmin(results['davies_bouldin'])]
        
        # 肘部法则（找拐点）
        wss_diff = np.diff(results['wss'])
        wss_diff_ratio = wss_diff[1:] / wss_diff[:-1]
        elbow_optimal = results['n_clusters'][np.argmin(wss_diff_ratio) + 2]
        
        print(f"轮廓系数最优聚类数: {silhouette_optimal}")
        print(f"Calinski-Harabasz指数最优聚类数: {calinski_optimal}")
        print(f"Davies-Bouldin指数最优聚类数: {davies_optimal}")
        print(f"肘部法则最优聚类数: {elbow_optimal}")
        
        # 综合选择（多数投票）
        suggestions = [silhouette_optimal, calinski_optimal, davies_optimal, elbow_optimal]
        self.best_n_clusters = int(np.median(suggestions))
        print(f"最终选择聚类数: {self.best_n_clusters}")
        
        return results
    
    def plot_cluster_metrics(self, metrics_results: dict, save_path: str = None):
        """绘制聚类评估指标图"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 轮廓系数
        axes[0, 0].plot(metrics_results['n_clusters'], metrics_results['silhouette'], 'bo-')
        axes[0, 0].set_title('Silhouette Score')
        axes[0, 0].set_xlabel('Number of Clusters')
        axes[0, 0].set_ylabel('Silhouette Score')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Calinski-Harabasz指数
        axes[0, 1].plot(metrics_results['n_clusters'], metrics_results['calinski_harabasz'], 'go-')
        axes[0, 1].set_title('Calinski-Harabasz Index')
        axes[0, 1].set_xlabel('Number of Clusters')
        axes[0, 1].set_ylabel('Calinski-Harabasz Index')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Davies-Bouldin指数
        axes[1, 0].plot(metrics_results['n_clusters'], metrics_results['davies_bouldin'], 'ro-')
        axes[1, 0].set_title('Davies-Bouldin Index')
        axes[1, 0].set_xlabel('Number of Clusters')
        axes[1, 0].set_ylabel('Davies-Bouldin Index (lower is better)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 肘部法则（WSS）
        axes[1, 1].plot(metrics_results['n_clusters'], metrics_results['wss'], 'mo-')
        axes[1, 1].set_title('Elbow Method (Within-cluster Sum of Squares)')
        axes[1, 1].set_xlabel('Number of Clusters')
        axes[1, 1].set_ylabel('WSS')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"聚类评估图已保存到: {save_path}")
        
        plt.show()
    
    def kmeans_clustering(self, X: pd.DataFrame, n_clusters: int = None) -> dict:
        """KMeans聚类"""
        if n_clusters is None:
            n_clusters = self.best_n_clusters
        
        X_scaled = self.scaler.fit_transform(X)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        results = {
            'algorithm': 'KMeans',
            'labels': labels,
            'centers': kmeans.cluster_centers_,
            'inertia': kmeans.inertia_,
            'n_iter': kmeans.n_iter_,
            'silhouette': silhouette_score(X_scaled, labels),
            'calinski_harabasz': calinski_harabasz_score(X_scaled, labels),
            'davies_bouldin': davies_bouldin_score(X_scaled, labels)
        }
        
        self.cluster_labels = labels
        self.cluster_centers = kmeans.cluster_centers_
        
        return results
    
    def hierarchical_clustering(self, X: pd.DataFrame, n_clusters: int = None, 
                               linkage_method: str = 'ward') -> dict:
        """层次聚类"""
        if n_clusters is None:
            n_clusters = self.best_n_clusters
        
        X_scaled = self.scaler.fit_transform(X)
        
        hierarchical = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_method,
            metric='euclidean'
        )
        labels = hierarchical.fit_predict(X_scaled)
        
        # 计算聚类中心
        centers = []
        for i in range(n_clusters):
            cluster_points = X_scaled[labels == i]
            if len(cluster_points) > 0:
                centers.append(cluster_points.mean(axis=0))
        
        results = {
            'algorithm': f'Hierarchical ({linkage_method})',
            'labels': labels,
            'centers': np.array(centers),
            'silhouette': silhouette_score(X_scaled, labels),
            'calinski_harabasz': calinski_harabasz_score(X_scaled, labels),
            'davies_bouldin': davies_bouldin_score(X_scaled, labels)
        }
        
        return results
    
    def gmm_clustering(self, X: pd.DataFrame, n_clusters: int = None) -> dict:
        """高斯混合模型聚类"""
        if n_clusters is None:
            n_clusters = self.best_n_clusters
        
        X_scaled = self.scaler.fit_transform(X)
        
        gmm = GaussianMixture(
            n_components=n_clusters,
            random_state=self.random_state,
            covariance_type='full'
        )
        labels = gmm.fit_predict(X_scaled)
        probabilities = gmm.predict_proba(X_scaled)
        
        results = {
            'algorithm': 'Gaussian Mixture Model',
            'labels': labels,
            'probabilities': probabilities,
            'centers': gmm.means_,
            'aic': gmm.aic(X_scaled),
            'bic': gmm.bic(X_scaled),
            'silhouette': silhouette_score(X_scaled, labels),
            'calinski_harabasz': calinski_harabasz_score(X_scaled, labels),
            'davies_bouldin': davies_bouldin_score(X_scaled, labels)
        }
        
        return results
    
    def dbscan_clustering(self, X: pd.DataFrame, eps: float = 0.5, 
                         min_samples: int = 5) -> dict:
        """DBSCAN密度聚类"""
        X_scaled = self.scaler.fit_transform(X)
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(X_scaled)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        
        # 计算聚类中心（排除噪声点）
        centers = []
        for i in range(n_clusters):
            cluster_points = X_scaled[labels == i]
            if len(cluster_points) > 0:
                centers.append(cluster_points.mean(axis=0))
        
        results = {
            'algorithm': 'DBSCAN',
            'labels': labels,
            'centers': np.array(centers) if centers else None,
            'n_clusters': n_clusters,
            'n_noise': sum(labels == -1)
        }
        
        # 计算评估指标（排除噪声点）
        if n_clusters > 1:
            non_noise_mask = labels != -1
            if sum(non_noise_mask) > 1 and len(np.unique(labels[non_noise_mask])) > 1:
                results['silhouette'] = silhouette_score(
                    X_scaled[non_noise_mask], labels[non_noise_mask]
                )
                results['calinski_harabasz'] = calinski_harabasz_score(
                    X_scaled[non_noise_mask], labels[non_noise_mask]
                )
                results['davies_bouldin'] = davies_bouldin_score(
                    X_scaled[non_noise_mask], labels[non_noise_mask]
                )
        
        return results
    
    def compare_clustering_algorithms(self, X: pd.DataFrame) -> pd.DataFrame:
        """比较不同聚类算法"""
        results_list = []
        
        # 确定最佳聚类数
        if self.best_n_clusters is None:
            self.determine_optimal_clusters(X)
        
        # KMeans
        kmeans_results = self.kmeans_clustering(X, self.best_n_clusters)
        results_list.append(kmeans_results)
        
        # 层次聚类（不同连接方式）
        for linkage_method in ['ward', 'complete', 'average']:
            hier_results = self.hierarchical_clustering(
                X, self.best_n_clusters, linkage_method
            )
            results_list.append(hier_results)
        
        # GMM
        gmm_results = self.gmm_clustering(X, self.best_n_clusters)
        results_list.append(gmm_results)
        
        # DBSCAN（自动确定聚类数）
        dbscan_results = self.dbscan_clustering(X)
        results_list.append(dbscan_results)
        
        # 汇总结果
        comparison_df = pd.DataFrame([
            {
                'Algorithm': r['algorithm'],
                'Silhouette': r.get('silhouette', np.nan),
                'Calinski-Harabasz': r.get('calinski_harabasz', np.nan),
                'Davies-Bouldin': r.get('davies_bouldin', np.nan),
                'Clusters': len(np.unique(r['labels'])) if 'labels' in r else r.get('n_clusters', np.nan),
                'Noise_Points': r.get('n_noise', 0)
            }
            for r in results_list
        ])
        
        # 排序（Silhouette分数越高越好）
        comparison_df = comparison_df.sort_values('Silhouette', ascending=False)
        
        return comparison_df
    
    def analyze_cluster_characteristics(self, X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
        """分析聚类特征"""
        X_scaled = self.scaler.fit_transform(X)
        
        cluster_stats = []
        for cluster_id in np.unique(labels):
            if cluster_id == -1:  # 噪声点
                continue
            
            cluster_data = X_scaled[labels == cluster_id]
            original_data = X.iloc[labels == cluster_id]
            
            # 计算每个特征的均值和标准差
            for i, col in enumerate(X.columns):
                cluster_stats.append({
                    'Cluster': cluster_id,
                    'Feature': col,
                    'Mean': cluster_data[:, i].mean(),
                    'Std': cluster_data[:, i].std(),
                    'Original_Mean': original_data[col].mean(),
                    'Original_Std': original_data[col].std(),
                    'N_Samples': len(cluster_data)
                })
        
        stats_df = pd.DataFrame(cluster_stats)
        
        # 找出每个聚类的特征特征（与总体均值差异最大的特征）
        overall_means = X.mean()
        
        cluster_profiles = []
        for cluster_id in np.unique(labels):
            if cluster_id == -1:
                continue
            
            cluster_features = stats_df[stats_df['Cluster'] == cluster_id]
            
            # 计算与总体均值的差异
            diffs = []
            for _, row in cluster_features.iterrows():
                diff = abs(row['Original_Mean'] - overall_means[row['Feature']])
                diffs.append((row['Feature'], diff, row['Original_Mean']))
            
            # 排序并取前5个
            diffs.sort(key=lambda x: x[1], reverse=True)
            
            profile = {
                'Cluster': cluster_id,
                'Size': cluster_features['N_Samples'].iloc[0],
                'Key_Features': [d[0] for d in diffs[:5]],
                'Feature_Differences': {d[0]: d[1] for d in diffs[:5]},
                'Feature_Values': {d[0]: d[2] for d in diffs[:5]}
            }
            
            cluster_profiles.append(profile)
        
        return pd.DataFrame(cluster_profiles)
    
    def plot_cluster_results(self, X: pd.DataFrame, labels: np.ndarray, 
                            algorithm_name: str, save_path: str = None):
        """绘制聚类结果"""
        X_scaled = self.scaler.fit_transform(X)
        
        # 使用PCA进行降维可视化
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=self.random_state)
        X_pca = pca.fit_transform(X_scaled)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 散点图
        scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], 
                                 c=labels, cmap='tab20', s=100, 
                                 alpha=0.7, edgecolors='k')
        axes[0].set_title(f'{algorithm_name} - Cluster Visualization (PCA)')
        axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        axes[0].grid(True, alpha=0.3)
        
        # 添加图例
        unique_labels = np.unique(labels)
        if len(unique_labels) <= 10:  # 只有聚类数量适中时才显示图例
            handles = [plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=scatter.cmap(scatter.norm(label)),
                                 markersize=10, markeredgecolor='k')
                      for label in unique_labels]
            axes[0].legend(handles, [f'Cluster {label}' for label in unique_labels],
                          title='Clusters', loc='best')
        
        # 箱线图（显示每个聚类的关键特征）
        cluster_data = []
        cluster_ids = []
        
        for cluster_id in np.unique(labels):
            if cluster_id == -1:  # 跳过噪声点
                continue
            
            cluster_scores = X_scaled[labels == cluster_id].mean(axis=1)
            cluster_data.append(cluster_scores)
            cluster_ids.extend([f'Cluster {cluster_id}'] * len(cluster_scores))
        
        if cluster_data:
            axes[1].boxplot(cluster_data, labels=[f'C{i}' for i in np.unique(labels) if i != -1])
            axes[1].set_title('Cluster Score Distribution')
            axes[1].set_ylabel('Average Standardized Score')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"聚类结果图已保存到: {save_path}")
        
        plt.show()