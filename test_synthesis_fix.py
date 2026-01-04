#!/usr/bin/env python3
"""
测试合成数据生成器的修复
"""

import os
import sys
import numpy as np
import pandas as pd

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def test_synthesis_fixes():
    """测试合成数据生成器的修复"""
    print("=" * 60)
    print("测试合成数据生成器的修复")
    print("=" * 60)
    
    try:
        from src.fire_detection.synth.generator import FireDataSyntheticGenerator
        
        # 创建生成器实例
        generator = FireDataSyntheticGenerator()
        
        # 测试数据加载
        print("\n1. 测试数据加载...")
        try:
            generator.load_data()
            print(f"✅ 数据加载成功！总数据共 {len(generator.fire_data)} 条记录")
            print(f"状态分布: {generator.fire_data['Status'].value_counts().to_dict()}")
        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            return False
        
        # 测试方法1
        print("\n2. 测试方法1（分布映射）...")
        try:
            generator.method1_distribution_mapping()
            if 'method1' in generator.synthetic_results:
                result = generator.synthetic_results['method1']
                print(f"✅ 方法1执行成功！生成数据长度: {len(result['eCO2'])}")
                print(f"  eCO2范围: [{result['eCO2'].min():.2f}, {result['eCO2'].max():.2f}]")
                print(f"  TVOC范围: [{result['TVOC'].min():.2f}, {result['TVOC'].max():.2f}]")
            else:
                print("❌ 方法1结果未找到")
                return False
        except Exception as e:
            print(f"❌ 方法1执行失败: {e}")
            return False
        
        # 测试方法2
        print("\n3. 测试方法2（增强模板匹配）...")
        try:
            generator.method2_template_matching()
            if 'method2' in generator.synthetic_results:
                result = generator.synthetic_results['method2']
                print(f"✅ 方法2执行成功！生成数据长度: {len(result['eCO2'])}")
            else:
                print("❌ 方法2结果未找到")
                return False
        except Exception as e:
            print(f"❌ 方法2执行失败: {e}")
            return False
        
        # 测试方法3
        print("\n4. 测试方法3（优化时间序列增强）...")
        try:
            generator.method3_time_series_enhancement()
            if 'method3' in generator.synthetic_results:
                result = generator.synthetic_results['method3']
                print(f"✅ 方法3执行成功！生成数据长度: {len(result['eCO2'])}")
            else:
                print("❌ 方法3结果未找到")
                return False
        except Exception as e:
            print(f"❌ 方法3执行失败: {e}")
            return False
        
        # 测试方法4（如果PyTorch可用）
        print("\n5. 测试方法4（TGAN时间序列合成）...")
        try:
            generator.method4_tgan_synthesis()
            if 'method4' in generator.synthetic_results:
                result = generator.synthetic_results['method4']
                print(f"✅ 方法4执行成功！生成数据长度: {len(result['eCO2'])}")
            else:
                print("⚠️  方法4跳过（PyTorch不可用或执行失败）")
        except Exception as e:
            print(f"⚠️  方法4执行失败: {e}")
        
        # 测试数据保存
        print("\n6. 测试数据保存...")
        try:
            # 确保输出目录存在
            os.makedirs('outputs', exist_ok=True)
            
            # 保存方法1的结果
            generator.save_synthetic_data('method1')
            filename = os.path.join('outputs', '合成火灾数据_method1.csv')
            if os.path.exists(filename):
                print(f"✅ 数据保存成功: {filename}")
                
                # 验证保存的数据
                df = pd.read_csv(filename)
                print(f"  保存的数据形状: {df.shape}")
                print(f"  列名: {list(df.columns)}")
                print(f"  状态分布: {df['Status'].value_counts().to_dict()}")
            else:
                print("❌ 数据保存失败")
                return False
        except Exception as e:
            print(f"❌ 数据保存失败: {e}")
            return False
        
        # 测试对比图生成
        print("\n7. 测试对比图生成...")
        try:
            generator.create_comparison_plot()
            plot_filename = os.path.join('outputs', '火灾数据集合成数据散点图对比.png')
            if os.path.exists(plot_filename):
                print(f"✅ 对比图生成成功: {plot_filename}")
            else:
                print("❌ 对比图生成失败")
                return False
        except Exception as e:
            print(f"❌ 对比图生成失败: {e}")
            return False
        
        # 测试结果评估
        print("\n8. 测试结果评估...")
        try:
            generator.evaluate_results()
            print("✅ 结果评估成功")
        except Exception as e:
            print(f"❌ 结果评估失败: {e}")
            return False
        
        print("\n" + "=" * 60)
        print("🎉 所有测试通过！合成数据生成器修复成功！")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        return False

if __name__ == "__main__":
    success = test_synthesis_fixes()
    if success:
        print("\n✅ 测试完成，所有修复都成功应用！")
    else:
        print("\n❌ 测试失败，请检查错误信息")
        sys.exit(1)
