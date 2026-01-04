#!/usr/bin/env python3
"""
测试修复后的TGAN方法
"""

import os
import sys
import numpy as np

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def test_tgan_fix():
    """测试修复后的TGAN方法"""
    print("=" * 60)
    print("测试修复后的TGAN方法")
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
        
        # 测试方法4（TGAN）
        print("\n2. 测试方法4（相关性约束TGAN）...")
        try:
            generator.method4_tgan_synthesis()
            if 'method4' in generator.synthetic_results:
                result = generator.synthetic_results['method4']
                print(f"✅ 方法4执行成功！生成数据长度: {len(result['eCO2'])}")
                print(f"  eCO2范围: [{result['eCO2'].min():.2f}, {result['eCO2'].max():.2f}]")
                print(f"  TVOC范围: [{result['TVOC'].min():.2f}, {result['TVOC'].max():.2f}]")
                print(f"  MQ139范围: [{result['MQ139'].min():.2f}, {result['MQ139'].max():.2f}]")
                print(f"  Temperature范围: [{result['Temperature'].min():.2f}, {result['Temperature'].max():.2f}]")
            else:
                print("❌ 方法4结果未找到")
                return False
        except Exception as e:
            print(f"❌ 方法4执行失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        # 测试结果评估
        print("\n3. 测试结果评估...")
        try:
            generator.evaluate_results()
            print("✅ 结果评估成功")
        except Exception as e:
            print(f"❌ 结果评估失败: {e}")
            return False
        
        print("\n" + "=" * 60)
        print("🎉 所有测试通过！TGAN修复成功！")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_tgan_fix()
    if success:
        print("\n✅ 测试完成，TGAN修复成功！")
    else:
        print("\n❌ 测试失败，请检查错误信息")
        sys.exit(1)
