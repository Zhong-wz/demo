# src/models/discriminant_analyzer.py
import pandas as pd
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

class DiscriminantAnalyzer:
    """判别分析器"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.best_model = None
        
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.3):
        """准备数据"""
        # 编码标签
        y_encoded = self.label_encoder.fit_transform(y)
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, 
            random_state=self.random_state, stratify=y_encoded
        )
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return (X_train_scaled, X_test_scaled, 
                y_train, y_test, X_train, X_test)
    
    def train_lda(self, X_train: np.ndarray, y_train: np.ndarray):
        """训练线性判别分析"""
        lda = LinearDiscriminantAnalysis()
        lda.fit(X_train, y_train)
        
        # 获取判别函数
        coef_df = pd.DataFrame(
            lda.coef_,
            columns=self.feature_names,
            index=[f'Discriminant Function {i+1}' 
                  for i in range(lda.coef_.shape[0])]
        )
        
        # 获取特征重要性
        importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': np.abs(lda.coef_).mean(axis=0)
        }).sort_values('Importance', ascending=False)
        
        self.models['LDA'] = {
            'model': lda,
            'coefficients': coef_df,
            'feature_importance': importance,
            'explained_variance_ratio': lda.explained_variance_ratio_
        }
        
        return lda
    
    def train_qda(self, X_train: np.ndarray, y_train: np.ndarray):
        """训练二次判别分析"""
        qda = QuadraticDiscriminantAnalysis()
        qda.fit(X_train, y_train)
        
        self.models['QDA'] = {
            'model': qda
        }
        
        return qda
    
    def train_logistic(self, X_train: np.ndarray, y_train: np.ndarray, 
                      multi_class: str = 'multinomial'):
        """训练逻辑回归"""
        logreg = LogisticRegression(
            multi_class=multi_class,
            random_state=self.random_state,
            max_iter=1000
        )
        logreg.fit(X_train, y_train)
        
        # 获取系数
        if multi_class == 'multinomial':
            coef_df = pd.DataFrame(
                logreg.coef_,
                columns=self.feature_names,
                index=self.label_encoder.classes_
            )
        else:
            coef_df = pd.DataFrame(
                logreg.coef_,
                columns=self.feature_names,
                index=['Coefficients']
            )
        
        # 特征重要性
        importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': np.abs(logreg.coef_).mean(axis=0)
        }).sort_values('Importance', ascending=False)
        
        self.models['Logistic Regression'] = {
            'model': logreg,
            'coefficients': coef_df,
            'feature_importance': importance
        }
        
        return logreg
    
    def compare_models(self, X_train: np.ndarray, X_test: np.ndarray,
                      y_train: np.ndarray, y_test: np.ndarray, 
                      cv: int = 5) -> pd.DataFrame:
        """比较不同判别模型"""
        results = []
        
        for name, model_info in self.models.items():
            model = model_info['model']
            
            # 训练集准确率
            train_score = model.score(X_train, y_train)
            
            # 测试集准确率
            test_score = model.score(X_test, y_test)
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv)
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            # 预测
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            results.append({
                'Model': name,
                'Train_Accuracy': train_score,
                'Test_Accuracy': test_score,
                'CV_Mean': cv_mean,
                'CV_Std': cv_std,
                'Accuracy': accuracy
            })
        
        results_df = pd.DataFrame(results).sort_values('Test_Accuracy', ascending=False)
        
        # 选择最佳模型
        best_idx = results_df['Test_Accuracy'].idxmax()
        self.best_model = self.models[results_df.loc[best_idx, 'Model']]['model']
        
        return results_df
    
    def plot_confusion_matrix(self, model, X_test: np.ndarray, 
                             y_test: np.ndarray, model_name: str,
                             save_path: str = None):
        """绘制混淆矩阵"""
        y_pred = model.predict(X_test)
        
        # 解码标签
        y_test_labels = self.label_encoder.inverse_transform(y_test)
        y_pred_labels = self.label_encoder.inverse_transform(y_pred)
        
        cm = confusion_matrix(y_test_labels, y_pred_labels, 
                             labels=self.label_encoder.classes_)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存到: {save_path}")
        
        plt.show()
        
        # 打印分类报告
        print(f"\nClassification Report - {model_name}:")
        print(classification_report(y_test_labels, y_pred_labels))
    
    def plot_feature_importance(self, model_name: str, top_n: int = 10,
                               save_path: str = None):
        """绘制特征重要性"""
        if model_name not in self.models or 'feature_importance' not in self.models[model_name]:
            print(f"No feature importance available for {model_name}")
            return
        
        importance_df = self.models[model_name]['feature_importance']
        
        plt.figure(figsize=(10, 6))
        top_features = importance_df.head(top_n)
        
        bars = plt.barh(range(len(top_features)), top_features['Importance'])
        plt.yticks(range(len(top_features)), top_features['Feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Feature Importance - {model_name}')
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width * 1.01, bar.get_y() + bar.get_height()/2,
                    f'{width:.3f}', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征重要性图已保存到: {save_path}")
        
        plt.show()
    
    def analyze_discriminant_functions(self, X: pd.DataFrame, y: pd.Series):
        """分析判别函数"""
        # 使用LDA获取判别函数
        X_scaled = self.scaler.fit_transform(X)
        y_encoded = self.label_encoder.fit_transform(y)
        
        lda = LinearDiscriminantAnalysis()
        lda.fit(X_scaled, y_encoded)
        
        # 获取判别得分
        X_lda = lda.transform(X_scaled)
        
        # 创建判别得分的DataFrame
        lda_columns = [f'LD{i+1}' for i in range(X_lda.shape[1])]
        lda_df = pd.DataFrame(X_lda, columns=lda_columns, index=X.index)
        lda_df['Actual_Label'] = y.values
        lda_df['Encoded_Label'] = y_encoded
        
        # 解释判别函数
        explained_variance = lda.explained_variance_ratio_
        
        print("判别函数解释方差比:")
        for i, ratio in enumerate(explained_variance):
            print(f"  LD{i+1}: {ratio:.2%}")
        
        # 判别函数与原始变量的关系
        coef_df = pd.DataFrame(
            lda.coef_,
            columns=X.columns,
            index=lda_columns
        )
        
        return {
            'lda_scores': lda_df,
            'explained_variance': explained_variance,
            'coefficients': coef_df,
            'model': lda
        }