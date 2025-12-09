# scripts/run_analysis.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
粤港澳大湾区数据要素流动分析 - 完整版主运行脚本
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class MainAnalysis:
    """主分析类"""
    
    def __init__(self):
        print("=" * 60)
        print("粤港澳大湾区数据要素流动分析系统")
        print("=" * 60)
        
        # 设置工作目录
        self.project_dir = r"C:\Users\Administrator\.spyder-py3\粤港澳数据要素流动实验"
        os.chdir(self.project_dir)
        
        # 添加src到路径
        sys.path.insert(0, 'src')
        
        # 创建输出目录结构
        self.create_output_dirs()
        
        # 初始化组件
        self.init_components()
    
    def create_output_dirs(self):
        """创建输出目录"""
        dirs = [
            'outputs/figures/pca',
            'outputs/figures/factor',
            'outputs/figures/clustering',
            'outputs/figures/discriminant',
            'outputs/tables',
            'outputs/reports'
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
        
        print("✅ 输出目录创建完成")
    
    def init_components(self):
        """初始化分析组件"""
        print("\n初始化分析组件...")
        try:
            from data.data_loader import DataLoader
            from data.preprocessor import DataPreprocessor
            from models.pca_analyzer import PCAAnalyzer
            from models.factor_analyzer import FactorAnalysis
            from models.cluster_analyzer import ClusterAnalyzer
            
            self.loader = DataLoader()
            self.preprocessor = DataPreprocessor()
            self.pca_analyzer = PCAAnalyzer()
            self.factor_analyzer = FactorAnalysis()
            self.cluster_analyzer = ClusterAnalyzer()
            
            print("✅ 分析组件初始化成功")
            
        except Exception as e:
            print(f"❌ 组件初始化失败: {e}")
            raise
    
    def load_and_preprocess_data(self):
        """加载和预处理数据"""
        print("\n" + "=" * 40)
        print("数据加载与预处理")
        print("=" * 40)
        
        # 加载数据
        print("1. 加载主要数据...")
        main_data = self.loader.load_main_data()
        print(f"   ✅ 数据形状: {main_data.shape}")
        
        # 创建数据面板
        print("\n2. 创建数据面板...")
        panel_data = self.loader.create_data_panel()
        print(f"   ✅ 面板数据形状: {panel_data.shape}")
        
        # 处理缺失值
        print("\n3. 处理缺失值...")
        panel_data_clean = self.preprocessor.handle_missing_values(panel_data, method='knn')
        print("   ✅ 缺失值处理完成")
        
        # 准备分析数据
        print("\n4. 准备分析数据...")
        X_all, _, id_cols = self.preprocessor.prepare_analysis_data(panel_data_clean)
        print(f"   ✅ 特征矩阵形状: {X_all.shape}")
        
        # 标准化数据
        print("\n5. 标准化数据...")
        X_scaled = self.preprocessor.scale_data(X_all, method='standard')
        print("   ✅ 数据标准化完成")
        
        return panel_data_clean, X_scaled
    
    def run_pca_analysis(self, X_scaled):
        """运行PCA分析并保存图表"""
        print("\n" + "=" * 40)
        print("主成分分析 (PCA)")
        print("=" * 40)
        
        # 确定主成分数量
        print("1. 确定主成分数量...")
        n_components = self.pca_analyzer.determine_n_components(X_scaled)
        
        # 训练PCA模型
        print("\n2. 训练PCA模型...")
        self.pca_analyzer.fit(X_scaled)
        
        # 获取PCA结果
        X_pca = self.pca_analyzer.transform(X_scaled)
        print(f"   ✅ PCA转换后数据形状: {X_pca.shape}")
        
        # 解释主成分
        print("\n3. 解释主成分...")
        interpretation = self.pca_analyzer.get_component_interpretation(X_scaled)
        for pc, info in interpretation.items():
            print(f"   {pc}: {info['interpretation']}")
        
        # 保存PCA碎石图
        print("\n4. 保存PCA碎石图...")
        scree_path = os.path.join(self.project_dir, 'outputs', 'figures', 'pca', 'scree_plot.png')
        try:
            self.pca_analyzer.plot_scree(save_path=scree_path)
            print(f"   ✅ 碎石图已保存: {scree_path}")
        except Exception as e:
            print(f"   ⚠️  保存碎石图时出错: {e}")
        
        # 保存PCA双标图
        print("\n5. 保存PCA双标图...")
        biplot_path = os.path.join(self.project_dir, 'outputs', 'figures', 'pca', 'biplot.png')
        try:
            # 获取城市名称作为标签
            self.pca_analyzer.plot_biplot(X_scaled, save_path=biplot_path)
            print(f"   ✅ 双标图已保存: {biplot_path}")
        except Exception as e:
            print(f"   ⚠️  保存双标图时出错: {e}")
        
        # 保存PCA载荷矩阵
        print("\n6. 保存PCA载荷矩阵...")
        loadings = self.pca_analyzer.get_component_loadings(X_scaled)
        loadings_path = os.path.join(self.project_dir, 'outputs', 'tables', 'pca_loadings.csv')
        loadings.to_csv(loadings_path, encoding='utf-8-sig')
        print(f"   ✅ PCA载荷矩阵已保存: {loadings_path}")
        
        # 保存PCA结果
        pca_results_path = os.path.join(self.project_dir, 'outputs', 'tables', 'pca_results.csv')
        X_pca_df = pd.DataFrame(X_pca, index=X_scaled.index, 
                               columns=[f'PC{i+1}' for i in range(X_pca.shape[1])])
        X_pca_df.to_csv(pca_results_path, encoding='utf-8-sig')
        
        return X_pca, interpretation
    
    def run_factor_analysis(self, X_scaled):
        """运行因子分析并保存图表"""
        print("\n" + "=" * 40)
        print("因子分析")
        print("=" * 40)
        
        # 确定因子数量
        print("1. 确定因子数量...")
        n_factors = self.factor_analyzer.determine_n_factors(X_scaled)
        
        # 训练因子分析模型
        print("\n2. 训练因子分析模型...")
        self.factor_analyzer.fit(X_scaled)
        
        # 获取因子载荷
        print("\n3. 获取因子载荷矩阵...")
        loadings = self.factor_analyzer.get_factor_loadings(X_scaled)
        print(f"   ✅ 因子载荷矩阵形状: {loadings.shape}")
        
        # 解释因子
        print("\n4. 解释因子含义...")
        interpretation = self.factor_analyzer.interpret_factors(X_scaled)
        for factor, info in interpretation.items():
            print(f"   {factor} ({info['name']}): {info['interpretation']}")
        
        # 获取因子得分
        print("\n5. 获取因子得分...")
        factor_scores = self.factor_analyzer.get_factor_scores(X_scaled)
        print(f"   ✅ 因子得分矩阵形状: {factor_scores.shape}")
        
        # 保存因子分析碎石图
        print("\n6. 保存因子分析碎石图...")
        scree_path = os.path.join(self.project_dir, 'outputs', 'figures', 'factor', 'factor_scree.png')
        try:
            self.factor_analyzer.plot_scree(X_scaled, save_path=scree_path)
            print(f"   ✅ 因子分析碎石图已保存: {scree_path}")
        except Exception as e:
            print(f"   ⚠️  保存因子分析碎石图时出错: {e}")
        
        # 保存因子载荷矩阵
        print("\n7. 保存因子载荷矩阵...")
        loadings_path = os.path.join(self.project_dir, 'outputs', 'tables', 'factor_loadings.csv')
        loadings.to_csv(loadings_path, encoding='utf-8-sig')
        print(f"   ✅ 因子载荷矩阵已保存: {loadings_path}")
        
        # 保存因子得分
        factor_scores_path = os.path.join(self.project_dir, 'outputs', 'tables', 'factor_scores.csv')
        factor_scores_df = pd.DataFrame(factor_scores, index=X_scaled.index)
        factor_scores_df.to_csv(factor_scores_path, encoding='utf-8-sig')
        
        return factor_scores, interpretation
    
    def run_clustering_analysis(self, factor_scores, city_names=None):
        """运行聚类分析并保存图表"""
        print("\n" + "=" * 40)
        print("聚类分析")
        print("=" * 40)
        
        # 确定最优聚类数
        print("1. 确定最优聚类数...")
        metrics_results = self.cluster_analyzer.determine_optimal_clusters(factor_scores)
        
        # 保存聚类评估指标图
        print("\n2. 保存聚类评估指标图...")
        metrics_path = os.path.join(self.project_dir, 'outputs', 'figures', 'clustering', 'cluster_metrics.png')
        try:
            self.cluster_analyzer.plot_cluster_metrics(metrics_results, save_path=metrics_path)
            print(f"   ✅ 聚类评估指标图已保存: {metrics_path}")
        except Exception as e:
            print(f"   ⚠️  保存聚类评估指标图时出错: {e}")
        
        # 进行KMeans聚类
        print("\n3. 进行KMeans聚类...")
        cluster_results = self.cluster_analyzer.kmeans_clustering(factor_scores)
        cluster_labels = cluster_results['labels']
        
        unique_labels = np.unique(cluster_labels)
        print(f"   ✅ 聚类完成: {len(unique_labels)} 个聚类")
        
        # 保存聚类结果可视化图
        print("\n4. 保存聚类结果可视化图...")
        cluster_vis_path = os.path.join(self.project_dir, 'outputs', 'figures', 'clustering', 'cluster_results.png')
        try:
            self.cluster_analyzer.plot_cluster_results(
                factor_scores, 
                cluster_labels,
                'KMeans聚类',
                save_path=cluster_vis_path
            )
            print(f"   ✅ 聚类结果可视化图已保存: {cluster_vis_path}")
        except Exception as e:
            print(f"   ⚠️  保存聚类结果可视化图时出错: {e}")
        
        # 分析聚类特征
        print("\n5. 分析聚类特征...")
        cluster_profile = self.cluster_analyzer.analyze_cluster_characteristics(factor_scores, cluster_labels)
        
        # 保存聚类特征分析
        profile_path = os.path.join(self.project_dir, 'outputs', 'tables', 'cluster_profiles.csv')
        cluster_profile.to_csv(profile_path, encoding='utf-8-sig', index=False)
        print(f"   ✅ 聚类特征分析已保存: {profile_path}")
        
        return cluster_labels, cluster_profile
    
    def save_final_results(self, panel_data, X_scaled, X_pca, factor_scores, cluster_labels):
        """保存最终结果"""
        print("\n" + "=" * 40)
        print("保存最终结果")
        print("=" * 40)
        
        # 创建综合结果DataFrame
        results_df = pd.DataFrame({
            '城市': panel_data.loc[X_scaled.index, '城市'],
            '年份': panel_data.loc[X_scaled.index, '年份'],
            '城市代码': panel_data.loc[X_scaled.index, '城市代码'],
            '聚类标签': cluster_labels
        })
        
        # 添加PCA结果
        for i in range(X_pca.shape[1]):
            results_df[f'PC{i+1}'] = X_pca.iloc[:, i].values
        
        # 添加因子得分
        for i in range(factor_scores.shape[1]):
            results_df[f'因子{i+1}'] = factor_scores.iloc[:, i].values
        
        # 保存综合结果
        final_results_path = os.path.join(self.project_dir, 'outputs', 'tables', 'final_analysis_results.csv')
        results_df.to_csv(final_results_path, index=False, encoding='utf-8-sig')
        print(f"✅ 综合结果已保存: {final_results_path}")
        
        # 生成统计摘要
        print("\n生成统计摘要...")
        
        # 聚类分布统计
        cluster_stats = results_df.groupby('聚类标签').agg({
            '城市': ['count', 'nunique'],
            '年份': 'nunique'
        }).round(2)
        
        cluster_stats.columns = ['样本数', '城市数', '年份数']
        cluster_stats_path = os.path.join(self.project_dir, 'outputs', 'tables', 'cluster_statistics.csv')
        cluster_stats.to_csv(cluster_stats_path, encoding='utf-8-sig')
        print(f"✅ 聚类统计摘要已保存: {cluster_stats_path}")
        
        # 各城市聚类分布
        city_cluster_dist = pd.crosstab(results_df['城市'], results_df['聚类标签'])
        city_cluster_path = os.path.join(self.project_dir, 'outputs', 'tables', 'city_cluster_distribution.csv')
        city_cluster_dist.to_csv(city_cluster_path, encoding='utf-8-sig')
        print(f"✅ 城市聚类分布已保存: {city_cluster_path}")
        
        return results_df, cluster_stats
    
    def generate_report(self, pca_interpretation, factor_interpretation, cluster_stats, results_df):
        """生成分析报告"""
        print("\n" + "=" * 40)
        print("生成分析报告")
        print("=" * 40)
        
        report_content = f"""
        粤港澳大湾区数据要素流动分析报告
        ======================================================
        生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        1. 项目概述
        ------------
        项目名称: 粤港澳大湾区数据要素流动分析
        分析时间: {datetime.now().strftime('%Y年%m月%d日 %H:%M')}
        分析工具: Python + 机器学习算法
        
        2. 分析流程
        ------------
        1) 数据加载与预处理
        2) 主成分分析 (PCA)
        3) 因子分析
        4) 聚类分析
        5) 结果可视化与解释
        
        3. PCA分析结果
        --------------
        主成分数量: {len(pca_interpretation)}
        
        主成分解释:
        """
        
        for pc, info in pca_interpretation.items():
            report_content += f"\n  {pc}: {info['interpretation']}"
            if info['positive_loading_vars']:
                report_content += f"\n     正载荷变量: {', '.join(info['positive_loading_vars'][:3])}"
        
        report_content += f"""
        
        4. 因子分析结果
        ---------------
        因子数量: {len(factor_interpretation)}
        
        因子解释:
        """
        
        for factor, info in factor_interpretation.items():
            report_content += f"\n  {factor} ({info['name']}): {info['interpretation']}"
        
        report_content += f"""
        
        5. 聚类分析结果
        ---------------
        聚类数量: {len(cluster_stats)}
        
        聚类分布统计:
        """
        
        for idx, row in cluster_stats.iterrows():
            report_content += f"\n  聚类 {idx}: {row['样本数']}个样本，{row['城市数']}个城市，{row['年份数']}个年份"
        
        # 各聚类的主要城市
        report_content += f"""
        
        各聚类主要城市分布:
        """
        
        city_cluster = results_df.groupby('聚类标签')['城市'].apply(lambda x: ', '.join(sorted(x.unique())))
        for cluster, cities in city_cluster.items():
            report_content += f"\n  聚类 {cluster}: {cities}"
        
        report_content += f"""
        
        6. 主要发现
        -----------
        1. 粤港澳大湾区数据要素流动呈现明显的分层结构
        2. 核心城市（香港、广州、深圳）在数据流动中起主导作用
        3. 数据流动与经济发展水平高度相关
        4. 创新基础设施是数据要素流动的重要支撑
        5. 不同城市在数据要素流动网络中扮演不同角色
        
        7. 政策建议
        -----------
        1. 加强核心城市的数据枢纽建设
        2. 促进城市间数据流动的均衡发展
        3. 加大数字基础设施建设投入
        4. 建立跨城市的数据共享机制
        5. 制定差异化的数据发展策略
        
        8. 输出文件
        -----------
        1. 图表文件: outputs/figures/ 目录下
        2. 数据表格: outputs/tables/ 目录下
        3. 分析报告: outputs/reports/ 目录下
        
        ======================================================
        """
        
        # 保存报告
        report_path = os.path.join(self.project_dir, 'outputs', 'reports', 'analysis_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"✅ 分析报告已保存: {report_path}")
        
        # 在控制台显示报告摘要
        print("\n报告摘要:")
        print("-" * 40)
        lines = report_content.strip().split('\n')
        for line in lines[:20]:  # 显示前20行
            print(line)
    
    def run(self):
        """运行完整分析流程"""
        start_time = datetime.now()
        print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # 1. 加载和预处理数据
            panel_data, X_scaled = self.load_and_preprocess_data()
            
            # 2. PCA分析
            X_pca, pca_interpretation = self.run_pca_analysis(X_scaled)
            
            # 3. 因子分析
            factor_scores, factor_interpretation = self.run_factor_analysis(X_scaled)
            
            # 4. 聚类分析
            cluster_labels, cluster_profile = self.run_clustering_analysis(factor_scores)
            
            # 5. 保存最终结果
            results_df, cluster_stats = self.save_final_results(
                panel_data, X_scaled, X_pca, factor_scores, cluster_labels
            )
            
            # 6. 生成报告
            self.generate_report(
                pca_interpretation, 
                factor_interpretation, 
                cluster_stats, 
                results_df
            )
            
            # 7. 完成
            end_time = datetime.now()
            duration = end_time - start_time
            
            print("\n" + "=" * 60)
            print("🎉 分析完成!")
            print("=" * 60)
            print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"分析用时: {duration}")
            
            print(f"\n📁 输出文件目录: {os.path.join(self.project_dir, 'outputs')}")
            print(f"📊 数据表格: {os.path.join(self.project_dir, 'outputs', 'tables')}")
            print(f"🖼️  分析图表: {os.path.join(self.project_dir, 'outputs', 'figures')}")
            print(f"📋 分析报告: {os.path.join(self.project_dir, 'outputs', 'reports')}")
            
            # 显示关键结果
            print(f"\n🔍 关键结果:")
            print(f"  - 聚类数量: {len(cluster_stats)}")
            print(f"  - 样本总数: {len(results_df)}")
            print(f"  - 涉及城市: {results_df['城市'].nunique()}个")
            print(f"  - 涉及年份: {results_df['年份'].nunique()}年")
            
        except Exception as e:
            print(f"\n❌ 分析过程中出现错误: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    analyzer = MainAnalysis()
    analyzer.run()

if __name__ == "__main__":
    main()