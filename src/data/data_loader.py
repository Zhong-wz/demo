# src/data/data_loader.py
import pandas as pd
import numpy as np
import os
import yaml
from typing import Dict, List, Tuple, Optional

class DataLoader:
    """数据加载器"""
    
    def __init__(self, config_path: str = None):
        print("初始化DataLoader...")
        
        # 获取当前文件所在目录，然后找到项目根目录
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        # 项目根目录：src/data -> src -> 项目根目录
        project_root = os.path.dirname(os.path.dirname(current_file_dir))
        
        if config_path is None:
            print("使用默认配置...")
            # 使用默认配置
            self.config = {
                'paths': {
                    'raw_data': 'data/raw',
                    'processed_data': 'data/processed'
                },
                'data': {
                    'main_data_file': 'main_data_advanced.csv',
                    'od_files': [
                        'od_matrix_2019.csv',
                        'od_matrix_2020.csv',
                        'od_matrix_2021.csv',
                        'od_matrix_2022.csv',
                        'od_matrix_2023.csv'
                    ],
                    'od_full_file': 'od_matrix_full.csv',
                    'years': [2019, 2020, 2021, 2022, 2023]
                }
            }
        else:
            print(f"加载配置文件: {config_path}")
            # 加载配置文件
            if not os.path.isabs(config_path):
                config_path = os.path.join(project_root, config_path)
            
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        
        # 设置路径
        self.raw_data_path = os.path.join(project_root, self.config['paths']['raw_data'])
        self.processed_data_path = os.path.join(project_root, self.config['paths']['processed_data'])
        
        # 确保目录存在
        os.makedirs(self.raw_data_path, exist_ok=True)
        os.makedirs(self.processed_data_path, exist_ok=True)
        
        print(f"原始数据路径: {self.raw_data_path}")
        print(f"处理数据路径: {self.processed_data_path}")
        print(f"检查原始数据目录是否存在: {os.path.exists(self.raw_data_path)}")
        print(f"目录内容: {os.listdir(self.raw_data_path) if os.path.exists(self.raw_data_path) else '目录不存在'}")
    
    def load_main_data(self) -> pd.DataFrame:
        """加载主要指标数据"""
        file_path = os.path.join(self.raw_data_path, 
                                self.config['data']['main_data_file'])
        
        print(f"正在加载文件: {file_path}")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 尝试不同的编码方式
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(file_path, encoding='gbk')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
        
        print(f"加载主要数据: {df.shape[0]}行, {df.shape[1]}列")
        return df
    
    def load_od_matrices(self) -> Dict[int, pd.DataFrame]:
        """加载OD矩阵数据"""
        od_matrices = {}
        
        for year, file_name in zip(self.config['data']['years'], 
                                  self.config['data']['od_files']):
            file_path = os.path.join(self.raw_data_path, file_name)
            
            if not os.path.exists(file_path):
                print(f"警告: OD文件不存在: {file_path}")
                continue
            
            df = pd.read_csv(file_path, encoding='utf-8')
            
            # 设置索引
            if '起点城市' in df.columns:
                df = df.set_index('起点城市')
            
            od_matrices[year] = df
            print(f"加载{year}年OD矩阵: {df.shape[0]}x{df.shape[1]}")
        
        return od_matrices
    
    def load_full_od_data(self) -> pd.DataFrame:
        """加载完整的OD面板数据"""
        file_path = os.path.join(self.raw_data_path, 
                                self.config['data']['od_full_file'])
        
        if not os.path.exists(file_path):
            print(f"警告: 完整OD文件不存在: {file_path}")
            return None
        
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"加载完整OD数据: {df.shape[0]}行, {df.shape[1]}列")
        return df
    
    def create_data_panel(self) -> pd.DataFrame:
        """创建分析用的数据面板"""
        main_df = self.load_main_data()
        
        # 选择用于降维和聚类的指标
        selected_columns = [
            # 数据流动指标
            '跨境数据传输总量_TB', '数据中心数量', '互联网国际出口带宽_Gbps',
            '数据交易额_亿元',
            # 经济指标
            'GDP_亿元', '人均GDP_万元', '数字经济核心产业增加值_亿元',
            '外贸进出口总额_亿元', '实际利用外资FDI_亿美元',
            # 创新指标
            '研发经费投入_亿元', '发明专利授权量', '高新技术企业数',
            '技术合同成交额_亿元',
            # 基础设施指标
            '5G基站数量', '算力规模_PFLOPS', '物联网连接数_万个'
        ]
        
        # 筛选存在的列
        existing_cols = [col for col in selected_columns if col in main_df.columns]
        print(f"找到 {len(existing_cols)} 个特征列")
        
        # 添加标识列
        panel_data = main_df[['城市', '年份', '城市代码'] + existing_cols].copy()
        
        # 处理缺失值（用前一年数据填充）
        panel_data = panel_data.sort_values(['城市', '年份'])
        for col in existing_cols:
            panel_data[col] = panel_data.groupby('城市')[col].fillna(method='ffill')
        
        # 标准化城市名称
        panel_data['城市'] = panel_data['城市'].astype(str).str.strip()
        
        print(f"创建数据面板: {panel_data.shape[0]}行, {panel_data.shape[1]}列")
        return panel_data
    
    def save_processed_data(self, df: pd.DataFrame, filename: str):
        """保存处理后的数据"""
        os.makedirs(self.processed_data_path, exist_ok=True)
        file_path = os.path.join(self.processed_data_path, filename)
        df.to_csv(file_path, index=False, encoding='utf-8')
        print(f"数据已保存到: {file_path}")